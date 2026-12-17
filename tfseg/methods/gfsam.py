"""GF-SAM (training-free) ported to DINOv3 + SAM3. Original: third_party/GF-SAM/matcher/GFSAM.py

The logic below follows GFSAM.predict() step by step (positive/negative priors, point selection,
one SAM mask per point, point-mask graph -> weakly connected components, cluster classification
with mask growth, point self-consistency, final mask selection). Function bodies are kept close
to the original so they can be diffed. Deviations (see NOTES.md): DINOv2 518px (37x37) ->
DINOv3 1024px (64x64) with the shared feature; SAM/SAM-HQ predict_torch batches -> SAM3 predict
per point.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csgraph

from tfseg.methods.base import Method


class GFSAM(Method):
    name = "gfsam"

    # ---------- entry ----------
    def predict(self, img, key=None):
        dev = self.enc.device
        self.device = dev
        H, W = img.shape[:2]
        self.input_size = (H, W)
        tf = self.enc(img, key)
        C, h, w = tf.shape
        self.encoder_feat_size = h
        tar_feats_sem = tf.flatten(1).T[None]                                  # 1, hw, C
        ref_feats_sem = torch.stack([rf.flatten(1).T for rf in self.ref_feats])  # S, hw, C
        ref_masks = torch.stack([torch.from_numpy(m.astype(np.float32)) for m in self.ref_masks])
        ref_masks = ref_masks[:, None].to(dev)                                   # S,1,H,W
        if ref_masks.sum() == 0:   # reference_masks_verification
            sh, sw = ref_masks.shape[-2:]
            ref_masks[..., sh // 2 - 7:sh // 2 + 7, sw // 2 - 7:sw // 2 + 7] = 1

        neg_sim_map, neg_mean_sim_map = self.generate_prior(tar_feats_sem, ref_feats_sem, 1 - ref_masks)
        sim_map, mean_sim_map = self.generate_prior(tar_feats_sem, ref_feats_sem, ref_masks)
        mean_sim_map_half = (mean_sim_map.max() + mean_sim_map.min()) / 2
        cross_sim_map = mean_sim_map * sim_map
        cross_sim_map = (cross_sim_map - cross_sim_map.min()) / (cross_sim_map.max() - cross_sim_map.min() + 1e-6)
        neg_std = (neg_mean_sim_map - neg_mean_sim_map.min()) / (neg_mean_sim_map.max() - neg_mean_sim_map.min() + 1e-6)
        neg_region = neg_std > cross_sim_map
        mean_sim_map_fil = cross_sim_map * ~neg_region

        coord_xy, coord_labels, sim_map_hot, coord_f = self.find_points(mean_sim_map_fil)
        soft = F.interpolate(mean_sim_map[None].float(), (H, W), mode="bilinear",
                             align_corners=False)[0, 0].add(1).div(2).clamp(0, 1).cpu().numpy()
        if len(coord_xy) == 0:
            return soft, np.zeros((H, W), bool)

        self.sam.set_image(img)
        tar_masks = self.generate_sam_masks(coord_xy, coord_labels)              # N,1,H,W
        comp_w, labels_w, _, _ = self.mask_cluster(tar_masks, coord_f, sim_map_hot)
        _, fgbg_labels, _, cls_scores = self.cluster_classification(
            tar_masks, labels_w, comp_w, mean_sim_map * mean_sim_map,
            neg_mean_sim_map * mean_sim_map_half, coord_f)
        selected = self.point_consistency_dis(tar_feats_sem, tar_masks, labels_w, comp_w,
                                              fgbg_labels, coord_f)
        pred, prob = self.triplet_selection_b(tar_masks, labels_w, selected, mean_sim_map,
                                              coord_f, cls_scores)
        return soft, pred[0].bool().cpu().numpy()

    # ---------- priors ----------
    def generate_prior(self, query_feat_high, supp_feat_high, s_mask):
        bsize, sp_sz2, _ = query_feat_high.size()
        sp_sz = int(math.sqrt(sp_sz2))
        similarities = self.generate_pixelwise_comparison(query_feat_high, supp_feat_high)
        corr_list, cos_list = [], []
        eps = 1e-7
        for st in range(len(supp_feat_high)):
            tmp_mask = s_mask[st].unsqueeze(0).float()
            tmp_mask = F.interpolate(tmp_mask, size=(sp_sz, sp_sz), mode="bilinear", align_corners=True)
            tmp_mask = tmp_mask.flatten(2).transpose(-1, -2)
            similarity = similarities[st] * tmp_mask
            cos_sim = similarity.mean(1).view(bsize, 1, sp_sz, sp_sz) / (tmp_mask.sum() / sp_sz2 + eps)
            similarity = similarity.max(1)[0].view(bsize, sp_sz2)
            corr_list.append(similarity.view(bsize, 1, sp_sz, sp_sz))
            cos_list.append(cos_sim)
        corr = torch.cat(corr_list, 1).mean(1)
        cos = torch.cat(cos_list, 1).mean(1)
        return corr, cos

    def generate_pixelwise_comparison(self, query_feat_high, supp_feat_high):
        out = []
        for supp_feat in supp_feat_high:
            tmp_supp = supp_feat.unsqueeze(0).contiguous()
            tmp_query = query_feat_high.contiguous().permute(0, 2, 1)
            qn = torch.norm(tmp_query, 2, 1, True)
            sn = torch.norm(tmp_supp, 2, 2, True)
            out.append(torch.bmm(tmp_supp, tmp_query) / (torch.bmm(sn, qn) + 1e-7))
        return out

    # ---------- points ----------
    def find_points(self, sim_map):
        sum_sim = sim_map.sum()
        topk = min(int(sum_sim), self.cfg.get("max_points", 128))
        if topk == 0 and sum_sim > 0:
            topk = 1
        flt = sim_map.flatten(0)
        hot = torch.zeros_like(flt)
        if topk > 0:
            hot[flt.topk(topk)[1]] = 1
        hot = hot.view(sim_map.shape[1], sim_map.shape[2]).cpu().numpy()
        points_f = np.argwhere(hot.T > 0)                       # (x, y) on feature grid
        # original: predictor.transform.apply_coords(points_f, grid) == scale grid -> image
        sx = self.input_size[1] / sim_map.shape[2]
        sy = self.input_size[0] / sim_map.shape[1]
        points = points_f.astype(np.float32) * np.array([sx, sy], np.float32)
        return points, np.ones(len(points), np.int32), hot, points_f

    def generate_sam_masks(self, coord_xy, coord_labels):
        out = []
        for p, l in zip(coord_xy, coord_labels):
            m, _, _ = self.sam.predict(point_coords=p[None], point_labels=np.array([l]),
                                       multimask_output=False)
            out.append(torch.from_numpy(np.asarray(m[:1])).to(self.device))
        return torch.stack(out).float()                         # N,1,H,W

    # ---------- graph ----------
    def mask_cluster(self, tar_masks, coord_f, sim_map_hot):
        hot = torch.as_tensor(sim_map_hot > 0, device=self.device, dtype=torch.float)
        rsz = F.interpolate(tar_masks.float(), (hot.shape[-2], hot.shape[-1]), mode="nearest").squeeze(1)
        adjacent = (rsz * hot.unsqueeze(0)).flatten(1)
        cf = torch.as_tensor(coord_f, device=self.device, dtype=torch.long)
        cf = cf[:, 1] * hot.shape[-1] + cf[:, 0]
        adj = adjacent[:, cf].cpu().numpy()
        ns, ls = csgraph.connected_components(adj, directed=True, connection="strong", return_labels=True)
        nw, lw = csgraph.connected_components(adj, directed=True, connection="weak", return_labels=True)
        return nw, lw, ns, ls

    def cluster_classification(self, tar_masks, cluster_labels, n_components, mean_sim_map, neg_map, coord_f):
        fs = self.encoder_feat_size
        cluster_labels = torch.as_tensor(cluster_labels, device=self.device, dtype=torch.long)
        fgbg_labels = torch.zeros_like(cluster_labels)
        fgbg_com_labels = torch.zeros(n_components, device=self.device, dtype=torch.long)
        cls_scores = torch.zeros_like(cluster_labels, dtype=torch.float)
        pos_region = (mean_sim_map > neg_map).float()
        for component in range(n_components):
            com_args = torch.where(cluster_labels == component)[0]
            union_mask = (tar_masks[com_args].sum(dim=0) > 0).float()
            union_mask = F.interpolate(union_mask.unsqueeze(0), (fs, fs), mode="bilinear", align_corners=False).squeeze(0)
            pos_score = (pos_region * union_mask).sum()
            neg_score = ((1 - pos_region) * union_mask).sum()
            fgbg_com_labels[component] = 1
            rsz = F.interpolate(tar_masks[com_args].float(), (fs, fs), mode="bilinear", align_corners=False)
            mask_scores = (rsz * (mean_sim_map - neg_map).unsqueeze(0)).sum(dim=(-1, -2, -3))
            mask_scores = mask_scores / (rsz.sum(dim=(-1, -2, -3)) + 1e-6)
            inner = torch.zeros_like(union_mask)
            for idx in mask_scores.argsort(descending=True):          # mask growth
                cur = rsz[idx] * (1 - inner)
                pos_score = (pos_region * cur).sum()
                neg_score = ((1 - pos_region) * cur).sum()
                if pos_score > neg_score:
                    inner += cur
                    fgbg_labels[com_args[idx]] = 1
            cls_scores[com_args] = pos_score - neg_score
        pseudo = (tar_masks[fgbg_labels == 1].sum(dim=0) > 0).float()
        return fgbg_com_labels, fgbg_labels, pseudo, cls_scores

    def point_consistency_dis(self, tar_feats_sem, tar_masks, cluster_labels, n_components, fgbg_labels, coord_f):
        fs = self.encoder_feat_size
        coord_f = torch.as_tensor(coord_f, device=self.device, dtype=torch.long)
        cluster_labels = torch.as_tensor(cluster_labels, device=self.device, dtype=torch.long)
        fgbg_labels = torch.as_tensor(fgbg_labels, device=self.device, dtype=torch.long)
        sims = []
        for component in range(n_components):
            com_args = torch.where(cluster_labels == component)[0]
            um = (tar_masks[com_args].sum(dim=0) > 0).float()
            um = F.interpolate(um.unsqueeze(0), (fs, fs), mode="bilinear", align_corners=False).squeeze(0)
            _, us = self.generate_prior(tar_feats_sem, tar_feats_sem, um.unsqueeze(0))
            sims.append(us)
        sims = torch.cat(sims, 0)
        coord_sims = sims[:, coord_f[:, 1], coord_f[:, 0]]
        dist = torch.cdist(coord_f.float(), coord_f.float())
        dl = torch.zeros_like(coord_sims)
        for idx in range(coord_f.shape[0]):
            for compo in range(n_components):
                com_args = torch.where(cluster_labels == compo)[0]
                dl[compo, idx] = dist[idx, com_args].min()
        dl[dl == 0] = 1
        coord_sims = coord_sims / dl
        _, argmax = coord_sims.max(dim=0)
        sel = torch.where(argmax == cluster_labels, 1, 0)
        for component in range(n_components):
            com_args = torch.where(cluster_labels == component)[0]
            c = sel[com_args].sum()
            if c < len(com_args) - c:
                sel[com_args] = 0
        pos = (sel * fgbg_labels) > 0
        waiting = ((sel + fgbg_labels) > 0).long() * 2
        waiting[pos] = 1
        return waiting

    def triplet_selection_b(self, tar_masks, cluster_labels, coord_se_labels, mean_sim_map, coord_f, cls_scores):
        pred = torch.zeros(self.input_size, device=self.device).unsqueeze(0)
        prob = torch.zeros(self.input_size, device=self.device).unsqueeze(0)
        sim_rsz = F.interpolate(mean_sim_map.unsqueeze(0).float(), self.input_size, mode="bilinear",
                                align_corners=False).squeeze(0)
        for idx, lab in enumerate(coord_se_labels):
            if lab == 1:
                pred += tar_masks[idx]
                cur = (sim_rsz * tar_masks[idx]).sum() / tar_masks[idx].sum() * tar_masks[idx]
                prob = torch.max(prob, cur)
        pred = (pred > 0).float()
        if pred.sum() == 0:
            cls_scores = cls_scores.clone()
            cls_scores[coord_se_labels != 2] = 0
            _, a = cls_scores.max(dim=0)
            pred += tar_masks[a]
            prob = (sim_rsz * tar_masks[a]).sum() / tar_masks[a].sum().clamp_min(1) * tar_masks[a]
        return pred, prob
