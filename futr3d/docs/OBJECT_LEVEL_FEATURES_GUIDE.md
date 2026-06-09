# Guide: Finding Object-Level Features in FUTR3D (COCOON / Task 1)

This guide helps you **trace where object-level features (query embeddings) appear in FUTR3D** and how to verify their shapes yourself. The goal is to understand the notion of "object-level features" from the COCOON paper in the context of FUTR3D's query-based design.

---

## 1. General methodology: How to find object-level features in a DETR-style detector

In any **query-based** (DETR-style) detector, object-level features usually follow this path:

1. **Queries**  
   A fixed set of learnable vectors (e.g. 900), each representing a potential object.

2. **Decoder**  
   Each query attends to:
   - **LiDAR features** (BEV / voxel features)
   - **Camera features** (multi-view image features)  
   via **cross-attention**. The decoder updates the query vectors.

3. **Output of the decoder**  
   The updated query vectors are the **object-level features** (one vector per query).  
   They are then fed to:
   - a **classification head** → class logits  
   - a **regression head** → 3D box parameters  

So the **object-level feature tensor** is the **decoder output**: shape `(batch_size, num_query, embed_dims)` (or with an extra decoder-layer dimension if you keep all layers). In FUTR3D, `embed_dims = 256` and `num_query = 900`.

**Tracing strategy:**

- Start from the **detector’s forward** (where the head is called).
- Go into the **bbox head’s forward** and find where it calls the **transformer**.
- Identify what the transformer **returns** (decoder hidden states).
- That return value is the object-level feature; then confirm it is passed to the cls/reg branches.

---

## 2. FUTR3D trace: Step-by-step

### Step 2.1 – Entry point: Where the head is called

**File:** `plugin/futr3d/models/detectors/futr3d.py`

- **Training:** `forward_pts_train` (around lines 273–307) calls:
  ```python
  outputs_classes, outputs_coords, aux_outs = \
      self.pts_bbox_head(pts_feats, img_feats, radar_feats, img_metas)
  ```
- **Inference:** `simple_test_pts` (around 354–366) does the same call.

So **object-level features are produced inside `pts_bbox_head`**, i.e. **FUTR3DHead**.

---

### Step 2.2 – Head forward: Queries and transformer

**File:** `plugin/futr3d/models/head/futr3d_head.py`

**2.2.1 Query embedding (initial “object” vectors)**

- Around **lines 102–108**: the head creates learnable embeddings for the queries:
  - `self.tgt_embed`: `(num_query, embed_dims)` → e.g. **(900, 256)**  
    This is the **content** part of each query.
  - `self.refpoint_embed`: `(num_query, anchor_size)` → reference points (e.g. 2D or 3D).
- Around **180–187**: these are combined into `query_embeds` and passed to the transformer.

So: **one sample → 900 queries → each query starts as a 256-d vector** (from `tgt_embed`).

**2.2.2 Where cross-attention happens**

- Around **190–203**: the head calls the transformer:
  ```python
  hs, init_reference, inter_references, ... = self.transformer(
      mlvl_pts_feats,    # LiDAR multi-level features
      mlvl_img_feats,    # Camera multi-level features
      radar_feats,
      mlvl_masks,
      query_embeds,
      ...
  )
  ```
- **`hs`** is the **decoder hidden states**: one vector per query, per decoder layer.  
  This is exactly the **object-level feature** (after LiDAR/camera/radar are fused via cross-attention).

**2.2.3 How the head uses the object-level feature**

- Around **204**: `hs = hs.permute(0, 2, 1, 3)`  
  So `hs` becomes **(num_dec_layers, batch_size, num_query, embed_dims)**.
- **208–227**: for each decoder layer `lvl`, `hs[lvl]` is passed to:
  - `self.cls_branches[lvl](hs[lvl])` → classification logits  
  - `self.reg_branches[lvl](hs[lvl])` → bbox regression  

So: **object-level feature = `hs`**. For the **last** decoder layer, **`hs[-1]`** has shape:

- **(batch_size, num_query, embed_dims)** = **(B, 900, 256)**.

That is the **fused object-level feature** (camera + LiDAR + optional radar) for each of the 900 potential objects.

---

### Step 2.3 – Transformer: Where cross-attention updates the query

**File:** `plugin/futr3d/models/utils/futr3d_transformer.py`

- **483–490**: the transformer splits `query_embed` into:
  - `tgt`: query content `(num_query, embed_dims)` (or broadcast to batch).
  - `reference_points`: used for deformable attention.
- **506–507**: `query` is permuted to **(num_query, batch_size, embed_dims)** and passed to the **decoder**.
- **509–528**: the decoder is called with:
  - `query`
  - `pts_feats` (LiDAR)
  - `img_feats` (camera)
  - `rad_feats` (radar)

So the **decoder** is where each query attends to LiDAR, camera, and radar; its output is the updated query embedding = object-level feature.

**File:** `plugin/futr3d/models/utils/futr3d_transformer.py` (decoder class)

- **73–151**: `FUTR3DTransformerDecoder.forward`:
  - Input `query`: **(num_query, bs, embed_dims)**.
  - Each **decoder layer** (around 124–129) updates `output` (the query).
  - If `return_intermediate=True`, **intermediate** collects the output of every layer; finally **torch.stack(intermediate)** is returned → **(num_layers, num_query, bs, embed_dims)**.

So the **object-level feature tensor** coming out of the transformer is exactly this stacked decoder output.

---

### Step 2.4 – Cross-attention implementation (LiDAR + camera → query)

**File:** `plugin/futr3d/models/utils/futr3d_attention.py`

- **FUTR3DAttention** (around 34–60): implements the cross-attention used in the decoder layers.
- It uses **LiDAR** (`pts_feats`) and **camera** (`img_feats`) (and optionally radar) to compute values/keys; the **query** is the current query embedding.
- Output shape is documented around 240: **(num_query, bs, embed_dims)** — i.e. one 256-d vector per query per sample.

So: **camera_feat + lidar_feat → (cross-attention) → updated query embedding = object-level feature**.

---

## 3. Summary: Where and what shape

| What | Where (file) | Where (concept) | Shape (typical) |
|------|----------------|------------------|------------------|
| Number of queries | Config: `num_query=900` | Head config | 900 |
| Embedding dimension | Config / head: `embed_dims=256` | Head, transformer, attention | 256 |
| Initial query content | `futr3d_head.py`: `self.tgt_embed.weight` | Before transformer | (900, 256) |
| **Object-level feature (decoder output)** | **`futr3d_head.py`**: variable **`hs`** after `self.transformer(...)` | After all decoder layers; one vector per query | **(num_dec_layers, B, 900, 256)** |
| Last-layer object feature | **`hs[-1]`** in `futr3d_head.py` | Used by cls/reg branches | **(B, 900, 256)** |

So:

- **One data sample** → **900 potential objects (queries)**.  
- **Each potential object** → **one object-level embedding** of dimension **256**.  
- **Equation:** `camera_feat_q + lidar_feat_q` (via cross-attention in the decoder) → **fused object feature (query embedding)**.

---

## 4. How to verify the shape yourself

### Option A: Add a print in the head (recommended)

In **`plugin/futr3d/models/head/futr3d_head.py`**, right after the line:

```python
hs = hs.permute(0, 2, 1, 3)
```

add:

```python
# Object-level features: (num_dec_layers, bs, num_query, embed_dims)
if torch.distributed.get_rank() == 0 or not torch.distributed.is_initialized():
    print("[FUTR3D] hs (object-level features) shape:", hs.shape)
    print("[FUTR3D] hs[-1] (last decoder layer) shape:", hs[-1].shape)
```

Then run a short training or one test step (e.g. one batch). You should see something like:

- `hs.shape` = `(7, B, 900, 256)` (if 6 decoder layers + possibly an extra dimension, depending on config).
- `hs[-1].shape` = `(B, 900, 256)`.

(Exactly 6 or 7 depends on `num_layers` in the transformer decoder config; the important part is **900** and **256**.)

### Option B: Use the verification script

See **`tools/verify_object_level_features.py`** (if present) for a minimal forward pass that prints the same shapes.

---

## 5. Config reference (where 900 and 256 come from)

**File:** e.g. `plugin/futr3d/configs/lidar_only/lidar_0075v_900q.py`

- `num_query=900` (around line 90) → 900 object queries.
- In `pts_bbox_head.transformer.decoder.transformerlayers`, `embed_dims=256` → object-level feature dimension 256.

---

## 6. COCOON mapping

- **COCOON:** “Object-level features from multi-modal perception.”
- **FUTR3D:**  
  - **Object-level feature** = **decoder output** `hs` in `FUTR3DHead`: one 256-d vector per query (per sample).  
  - **Multi-modal** = LiDAR (`pts_feats`) + camera (`img_feats`) (+ optional radar) fused in **FUTR3DAttention** inside the transformer decoder.  
  - So **`hs`** (and in practice **`hs[-1]`**) is the tensor you would use for uncertainty-aware fusion or downstream tasks in a COCOON-like design.
