//! Pure-Rust contiguous SIMD-friendly vector gallery for online MTMC association.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

pub type PlateEntryTuple = (
    String,       // tracklet_uid
    String,       // global_id
    String,       // camera_id
    String,       // class_name
    i64,          // t_start_ms
    i64,          // t_end_ms
    Vec<f32>,     // primary embedding
    Option<Vec<f32>>, // optional alt embedding
    (f32, f32),   // part_vis
);

pub type SearchHitTuple = (
    String,         // tracklet_uid
    String,         // global_id
    String,         // camera_id
    String,         // class_name
    i64,            // t_start_ms
    i64,            // t_end_ms
    Option<String>, // plate_text
    f32,            // cosine similarity
    (f32, f32),     // part_vis
);

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (x, y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn norm2_slice(a: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in a {
        sum += x * x;
    }
    sum
}

#[inline]
fn part_aware_sim(
    q: &[f32],
    p: &[f32],
    q_vis: (f32, f32),
    p_vis: (f32, f32),
    occ_threshold: f32,
) -> f32 {
    let dim = q.len();
    if dim < 512 {
        let d = dot_slice(q, p);
        let denom = (norm2_slice(q).sqrt() * norm2_slice(p).sqrt()).max(1e-12);
        return (d / denom).clamp(-1.0, 1.0);
    }
    let v_up = q_vis.0.min(p_vis.0);
    let v_lo = q_vis.1.min(p_vis.1);
    if v_up >= occ_threshold && v_lo >= occ_threshold {
        return dot_slice(q, p).clamp(-1.0, 1.0);
    }
    let wu = if v_up >= occ_threshold { 1.0f32 } else { 0.15f32 };
    let wl = if v_lo >= occ_threshold { 1.0f32 } else { 0.15f32 };
    let wu2 = wu * wu;
    let wl2 = wl * wl;

    let dg = dot_slice(&q[..256], &p[..256]);
    let du = dot_slice(&q[256..384], &p[256..384]);
    let dl = dot_slice(&q[384..512], &p[384..512]);

    let qn = (norm2_slice(&q[..256]) + wu2 * norm2_slice(&q[256..384]) + wl2 * norm2_slice(&q[384..512])).sqrt();
    let pn = (norm2_slice(&p[..256]) + wu2 * norm2_slice(&p[256..384]) + wl2 * norm2_slice(&p[384..512])).sqrt();
    let denom = (qn * pn).max(1e-12);
    ((dg + wu2 * du + wl2 * dl) / denom).clamp(-1.0, 1.0)
}

fn l2_norm_copy(v: &[f32]) -> Vec<f32> {
    let n = norm2_slice(v).sqrt().max(1e-12);
    v.iter().map(|&x| x / n).collect()
}

#[pyclass(name = "PyRustVectorGallery")]
pub struct PyRustVectorGallery {
    dim: usize,
    embs: Vec<f32>,
    alt_embs: Vec<f32>,
    has_alt: Vec<bool>,
    uids: Vec<String>,
    global_ids: Vec<String>,
    camera_ids: Vec<String>,
    class_names: Vec<String>,
    t_start_ms: Vec<i64>,
    t_end_ms: Vec<i64>,
    plates: Vec<Option<String>>,
    part_vis: Vec<(f32, f32)>,
    uid_to_idx: HashMap<String, usize>,
    plate_to_indices: HashMap<String, Vec<usize>>,
}

impl PyRustVectorGallery {
    fn detach_plate_index(&mut self, plate: &str, idx: usize) {
        if let Some(vec) = self.plate_to_indices.get_mut(plate) {
            if let Some(pos) = vec.iter().position(|&x| x == idx) {
                vec.swap_remove(pos);
            }
            if vec.is_empty() {
                self.plate_to_indices.remove(plate);
            }
        }
    }

    fn replace_plate_index(&mut self, plate: &str, old_idx: usize, new_idx: usize) {
        if let Some(vec) = self.plate_to_indices.get_mut(plate) {
            for item in vec.iter_mut() {
                if *item == old_idx {
                    *item = new_idx;
                }
            }
        }
    }

    fn remove_at(&mut self, idx: usize) {
        let last = self.uids.len() - 1;
        let removed_uid = self.uids[idx].clone();
        let removed_plate = self.plates[idx].clone();
        if let Some(ref p) = removed_plate {
            self.detach_plate_index(p, idx);
        }
        self.uid_to_idx.remove(&removed_uid);

        if idx != last {
            let moved_uid = self.uids[last].clone();
            let moved_plate = self.plates[last].clone();
            let start_idx = idx * self.dim;
            let start_last = last * self.dim;
            for k in 0..self.dim {
                self.embs[start_idx + k] = self.embs[start_last + k];
                self.alt_embs[start_idx + k] = self.alt_embs[start_last + k];
            }
            self.has_alt[idx] = self.has_alt[last];
            self.uids[idx] = moved_uid.clone();
            self.global_ids[idx] = self.global_ids[last].clone();
            self.camera_ids[idx] = self.camera_ids[last].clone();
            self.class_names[idx] = self.class_names[last].clone();
            self.t_start_ms[idx] = self.t_start_ms[last];
            self.t_end_ms[idx] = self.t_end_ms[last];
            self.plates[idx] = moved_plate.clone();
            self.part_vis[idx] = self.part_vis[last];

            self.uid_to_idx.insert(moved_uid, idx);
            if let Some(ref mp) = moved_plate {
                self.replace_plate_index(mp, last, idx);
            }
        }

        let new_len = last * self.dim;
        self.embs.truncate(new_len);
        self.alt_embs.truncate(new_len);
        self.has_alt.pop();
        self.uids.pop();
        self.global_ids.pop();
        self.camera_ids.pop();
        self.class_names.pop();
        self.t_start_ms.pop();
        self.t_end_ms.pop();
        self.plates.pop();
        self.part_vis.pop();
    }
}

#[pymethods]
impl PyRustVectorGallery {
    #[new]
    #[pyo3(signature = (dim = 512))]
    fn new(dim: usize) -> PyResult<Self> {
        if dim == 0 {
            return Err(PyValueError::new_err("dim must be > 0"));
        }
        Ok(Self {
            dim,
            embs: Vec::new(),
            alt_embs: Vec::new(),
            has_alt: Vec::new(),
            uids: Vec::new(),
            global_ids: Vec::new(),
            camera_ids: Vec::new(),
            class_names: Vec::new(),
            t_start_ms: Vec::new(),
            t_end_ms: Vec::new(),
            plates: Vec::new(),
            part_vis: Vec::new(),
            uid_to_idx: HashMap::new(),
            plate_to_indices: HashMap::new(),
        })
    }

    fn __len__(&self) -> usize {
        self.uids.len()
    }

    fn clear(&mut self) {
        self.embs.clear();
        self.alt_embs.clear();
        self.has_alt.clear();
        self.uids.clear();
        self.global_ids.clear();
        self.camera_ids.clear();
        self.class_names.clear();
        self.t_start_ms.clear();
        self.t_end_ms.clear();
        self.plates.clear();
        self.part_vis.clear();
        self.uid_to_idx.clear();
        self.plate_to_indices.clear();
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (uid, global_id, camera_id, class_name, t_start_ms, t_end_ms, emb, alt_emb = None, part_vis = (1.0, 1.0), plate_text = None))]
    fn upsert(
        &mut self,
        uid: String,
        global_id: String,
        camera_id: String,
        class_name: String,
        t_start_ms: i64,
        t_end_ms: i64,
        emb: Vec<f32>,
        alt_emb: Option<Vec<f32>>,
        part_vis: (f32, f32),
        plate_text: Option<String>,
    ) -> PyResult<()> {
        if emb.len() != self.dim {
            return Err(PyValueError::new_err(format!(
                "emb len {} != gallery dim {}",
                emb.len(),
                self.dim
            )));
        }
        if let Some(ref alt) = alt_emb {
            if alt.len() != self.dim {
                return Err(PyValueError::new_err(format!(
                    "alt_emb len {} != gallery dim {}",
                    alt.len(),
                    self.dim
                )));
            }
        }
        let norm_emb = l2_norm_copy(&emb);
        let norm_alt = alt_emb.as_ref().map(|a| l2_norm_copy(a));

        if let Some(&idx) = self.uid_to_idx.get(&uid) {
            if let Some(old_p) = self.plates[idx].clone() {
                if plate_text.as_deref() != Some(old_p.as_str()) {
                    self.detach_plate_index(&old_p, idx);
                }
            }
            if let Some(ref np) = plate_text {
                if self.plates[idx].as_deref() != Some(np.as_str()) {
                    self.plate_to_indices.entry(np.clone()).or_default().push(idx);
                }
            }
            let base = idx * self.dim;
            self.embs[base..base + self.dim].copy_from_slice(&norm_emb);
            if let Some(ref na) = norm_alt {
                self.alt_embs[base..base + self.dim].copy_from_slice(na);
                self.has_alt[idx] = true;
            } else {
                self.has_alt[idx] = false;
            }
            self.global_ids[idx] = global_id;
            self.camera_ids[idx] = camera_id;
            self.class_names[idx] = class_name;
            self.t_start_ms[idx] = t_start_ms;
            self.t_end_ms[idx] = t_end_ms;
            self.plates[idx] = plate_text;
            self.part_vis[idx] = part_vis;
            return Ok(());
        }

        let idx = self.uids.len();
        self.embs.extend_from_slice(&norm_emb);
        if let Some(ref na) = norm_alt {
            self.alt_embs.extend_from_slice(na);
            self.has_alt.push(true);
        } else {
            self.alt_embs.resize(self.alt_embs.len() + self.dim, 0.0);
            self.has_alt.push(false);
        }
        if let Some(ref np) = plate_text {
            self.plate_to_indices.entry(np.clone()).or_default().push(idx);
        }
        self.uid_to_idx.insert(uid.clone(), idx);
        self.uids.push(uid);
        self.global_ids.push(global_id);
        self.camera_ids.push(camera_id);
        self.class_names.push(class_name);
        self.t_start_ms.push(t_start_ms);
        self.t_end_ms.push(t_end_ms);
        self.plates.push(plate_text);
        self.part_vis.push(part_vis);
        Ok(())
    }

    fn update_global_id(&mut self, old_gid: &str, new_gid: &str) -> usize {
        let mut updated = 0usize;
        for g in self.global_ids.iter_mut() {
            if g == old_gid {
                *g = new_gid.to_string();
                updated += 1;
            }
        }
        updated
    }

    fn evict_older_than(&mut self, cutoff_ms: i64) -> usize {
        let mut evicted = 0usize;
        let mut i = 0usize;
        while i < self.uids.len() {
            if self.t_end_ms[i] < cutoff_ms {
                self.remove_at(i);
                evicted += 1;
            } else {
                i += 1;
            }
        }
        evicted
    }

    fn lookup_by_plate(&self, plate_text: &str) -> Vec<PlateEntryTuple> {
        let Some(indices) = self.plate_to_indices.get(plate_text) else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(indices.len());
        for &idx in indices {
            let base = idx * self.dim;
            let alt = if self.has_alt[idx] {
                Some(self.alt_embs[base..base + self.dim].to_vec())
            } else {
                None
            };
            out.push((
                self.uids[idx].clone(),
                self.global_ids[idx].clone(),
                self.camera_ids[idx].clone(),
                self.class_names[idx].clone(),
                self.t_start_ms[idx],
                self.t_end_ms[idx],
                self.embs[base..base + self.dim].to_vec(),
                alt,
                self.part_vis[idx],
            ));
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (query_emb, *, exclude_cam = None, allowed_classes = None, min_t_ms = None, max_t_ms = None, top_k = 10, query_part_vis = (1.0, 1.0)))]
    fn search(
        &self,
        query_emb: Vec<f32>,
        exclude_cam: Option<String>,
        allowed_classes: Option<Vec<String>>,
        min_t_ms: Option<i64>,
        max_t_ms: Option<i64>,
        top_k: usize,
        query_part_vis: (f32, f32),
    ) -> PyResult<Vec<SearchHitTuple>> {
        if query_emb.len() != self.dim {
            return Err(PyValueError::new_err(format!(
                "query_emb len {} != gallery dim {}",
                query_emb.len(),
                self.dim
            )));
        }
        if top_k == 0 || self.uids.is_empty() {
            return Ok(Vec::new());
        }
        let q = l2_norm_copy(&query_emb);
        let cls_filter: Option<HashSet<String>> =
            allowed_classes.map(|v| v.into_iter().collect());

        let mut scored: Vec<(usize, f32)> = Vec::new();
        for idx in 0..self.uids.len() {
            if let Some(ref ex_cam) = exclude_cam {
                if &self.camera_ids[idx] == ex_cam {
                    continue;
                }
            }
            if let Some(ref cf) = cls_filter {
                if !cf.contains(&self.class_names[idx]) {
                    continue;
                }
            }
            if let Some(lo) = min_t_ms {
                if self.t_end_ms[idx] < lo {
                    continue;
                }
            }
            if let Some(hi) = max_t_ms {
                if self.t_start_ms[idx] > hi {
                    continue;
                }
            }
            let base = idx * self.dim;
            let pv = self.part_vis[idx];
            let mut best_sim = part_aware_sim(&q, &self.embs[base..base + self.dim], query_part_vis, pv, 0.40);
            if self.has_alt[idx] {
                let alt_sim = part_aware_sim(
                    &q,
                    &self.alt_embs[base..base + self.dim],
                    query_part_vis,
                    pv,
                    0.40,
                );
                if alt_sim > best_sim {
                    best_sim = alt_sim;
                }
            }
            scored.push((idx, best_sim));
        }

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| self.uids[a.0].cmp(&self.uids[b.0]))
        });
        scored.truncate(top_k);

        Ok(scored
            .into_iter()
            .map(|(idx, sim)| {
                (
                    self.uids[idx].clone(),
                    self.global_ids[idx].clone(),
                    self.camera_ids[idx].clone(),
                    self.class_names[idx].clone(),
                    self.t_start_ms[idx],
                    self.t_end_ms[idx],
                    self.plates[idx].clone(),
                    sim,
                    self.part_vis[idx],
                )
            })
            .collect())
    }
}
