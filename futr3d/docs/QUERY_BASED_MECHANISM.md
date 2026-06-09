# Task 3: Query-Based Mechanism in FUTR3D (Conceptual)

This document explains what a “query” means in FUTR3D, why queries are “potential objects,” why many do not correspond to real objects, and why their embeddings can be treated as object-level features.

---

## 1. What is a “query” in FUTR3D?

A **query** in FUTR3D is a **learnable vector** (e.g. 256-dimensional) that the model uses to represent **one candidate object** in the scene.

- **Where it lives:** The head keeps a fixed set of query embeddings, e.g. `self.tgt_embed` of shape `(num_query, embed_dims)` → **(900, 256)**.
- **Role in the network:** These vectors are the “content” of the decoder: they are updated by cross-attention with LiDAR (and optionally camera/radar) features. After the decoder, **each query is one 256-d vector** that summarizes the information the model has gathered for that candidate.
- **What it produces:** Each query is passed through:
  - a **classification branch** → class logits (e.g. 10 classes),
  - a **regression branch** → one predicted 3D bounding box.

So in code terms: **one query = one row in the decoder output tensor `hs`** (e.g. `hs[-1]` has shape `(batch_size, 900, 256)`). Query index `i` gives you one object-level feature and one predicted box.

---

## 2. Why are queries called “potential objects”?

Because the model is **not told** where the objects are. It is given:

- a fixed number of “slots” (the 900 queries), and  
- the task to explain the scene using those slots.

So each query is a **slot for a potential object**. The decoder’s job is to make each slot either:

- **Bind to a real object** (car, pedestrian, etc.) and predict its class and box, or  
- **Stay as “no object”** (background).

So “potential object” = “this slot might end up being an object, or it might stay background.”

---

## 3. Why do many queries not correspond to real objects?

In a typical driving scene there are only **tens of objects** (e.g. 10–50), but the model uses **900 queries**.

- **One-to-one matching at training:** During training, the Hungarian assigner matches **at most** as many queries to ground-truth objects as there are GTs. So if there are 20 GT objects, at most 20 queries get a “positive” assignment; the other **880** are treated as background (no object).
- **At inference:** The model still outputs 900 boxes. We **filter** them:
  - by **score** (classification confidence),
  - by **NMS** and other post-processing,

and keep only the top detections (e.g. a few hundred or fewer). So in practice only a small subset of the 900 queries end up as final detections; the rest are discarded as low-score or duplicate.

So: **many queries do not correspond to real objects** because (1) there are far fewer real objects than queries, and (2) at test time we explicitly filter out low-confidence and redundant predictions.

---

## 4. Why can query embeddings be treated as object-level features?

After the decoder:

- **Each query embedding** (each row of `hs[-1]`) is a **single vector** that has attended to the scene (LiDAR/camera/radar) and been refined by self- and cross-attention.
- So it carries **per-candidate** information: “what the model thinks is at this slot.”
- That is exactly what is usually meant by **object-level feature**: one vector per (potential) object, summarizing appearance/geometry for that candidate.

Therefore:

- **Object-level feature** = **decoder output for one query** = one 256-d vector in `hs[-1][batch_idx, query_idx, :]`.
- They are “object-level” in the sense that each vector corresponds to **one predicted object candidate** (one query), not to a pixel or a voxel. For downstream tasks (e.g. uncertainty, fusion), you can use these 256-d vectors as the object-level representation and optionally **filter to assigned or high-score queries** (e.g. only those matched to a GT box at training, or only top-k at inference).

---

## 5. Short summary

| Concept | Meaning in FUTR3D |
|--------|--------------------|
| **Query** | A learnable 256-d vector representing one candidate object; 900 such vectors per frame. |
| **Potential object** | Each query is a slot that may bind to a real object or stay as background. |
| **Many queries ≠ real objects** | Only a small number of queries are assigned to GT (training) or kept after score/NMS (inference). |
| **Object-level feature** | The decoder output for one query = one 256-d embedding = one object-level feature; can be filtered by assignment or score. |

For a concrete check (shapes, num_query, embed_dims, and filtering by gt_bbox), run the demo script:

```bash
python tools/run_one_demo_forward.py plugin/futr3d/configs/lidar_only/lidar_0075v_900q.py --synthetic-gt
```

---

## FAQ: What is bs? Why do "filter by assigned gt" numbers look weird?

- **bs** = batch size: how many samples (e.g. frames) are in this forward pass. So `hs[-1].shape = (1, 900, 256)` means bs=1 (one frame), 900 queries, 256-d each. The first index `b` in `hs[-1][b, i, :]` is the sample index (0 to bs-1).

- **Filter by assigned gt**: The demo prints something like *Assigned query indices: [147, 308, 428, 459, 463]*. Those are **which of the 900 query slots** were matched to the 5 ground-truth boxes. They look "weird" because the Hungarian assigner picks the **best-matching** query for each GT (by cost), not query 0, 1, 2, 3, 4. With an untrained model, the best matches can be any indices in 0..899, and they change each run. So we **filter** the 900 object-level features down to just those 5 (one per GT), giving shapes (5, 256) for features and (5, 9) for the corresponding GT boxes.
