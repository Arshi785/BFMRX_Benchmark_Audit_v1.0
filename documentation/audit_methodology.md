# Audit Methodology: Mathematical & Algorithmic Formulation

This document provides the formal mathematical and algorithmic specifications for the cryptographic, pixel-level, and perceptual hashing procedures, the graph connected-components formulation, and the Mixed-Integer Linear Programming (MILP) partition optimization model.

---

## 1. Multi-Tier Image Equivalence Detection

### 1.1 Tier 1: Exact File Duplication (Raw Byte MD5)
For each raw image file $F_i$, the byte stream is hashed using MD5:
$$H_{\text{MD5}}(F_i) \in \{0, 1\}^{128}$$
Two images are byte-identical if and only if $H_{\text{MD5}}(F_i) = H_{\text{MD5}}(F_j)$. Across all 10,581 radiographs, this identified exactly 3,888 unique file digests (6,693 duplicate files).

### 1.2 Tier 2: Decoded Uncompressed Pixel Matrix (SHA-256)
Each radiograph is decoded into an uncompressed 2D luminance array using ITU-R BT.601 integer arithmetic:
$$Y = \left\lfloor \frac{299R + 587G + 114B}{1000} \right\rfloor$$
The contiguous byte array of $Y$ at native image resolution is hashed via SHA-256:
$$H_{\text{Pixel}}(F_i) = \text{SHA-256}(\text{bytes}(Y)) \in \{0, 1\}^{256}$$
This identifies identical visual pixel content across differing file containers, compression artifacts, or metadata tags.

### 1.3 Tier 3: Transformation-Invariant Perceptual Hashing (Dihedral dHash)
To detect rotated, reflected, and re-encoded copies, difference hashing (dHash) was formulated under the dihedral group $D_4$:
1. The 8-bit luminance image $Y$ is resampled to a $9 \times 8$ grid (9 columns, 8 rows) using bilinear interpolation, which acts as a low-pass filter suppressing high-frequency compression noise.
2. For each row $r \in \{0, \dots, 7\}$ and column $c \in \{0, \dots, 7\}$, the gradient bit is defined by horizontal luminance comparison:
   $$B(r, c) = \begin{cases} 1 & \text{if } P(r, c) > P(r, c + 1) \\ 0 & \text{otherwise} \end{cases}$$
3. The resulting $8 \times 8 = 64$ bits are packed into an unsigned 64-bit integer.
4. To establish invariance to planar rotations and reflections, the hash is evaluated across all eight poses in the dihedral group $D_4$ (rotations by $0^\circ, 90^\circ, 180^\circ, 270^\circ$, each with and without horizontal mirroring):
   $$g \cdot x \quad \text{for } g \in D_4$$
5. The perceptual Hamming distance between image $i$ and image $j$ is the minimum distance across all eight poses:
   $$\theta(i, j) = \min_{g \in D_4} \operatorname{Hamming}\left(\operatorname{dHash}(x_i), \operatorname{dHash}(g \cdot x_j)\right)$$
6. Three decision levels were evaluated:
   - $\theta = 0$ bits: Identical gradient structure under $D_4$ (rigid rotation/reflection invariance).
   - $1 \le \theta \le 5$ bits: Operational strict near-duplicate threshold ($\ge 92.19\%$ bit concordance). In the empirical random-pair sample, these distances lie well below the observed mean of $22.60 \pm 6.36$ bits. This comparison is descriptive only; it does not establish a validated false-positive probability or matching precision.
   - $6 \le \theta \le 10$ bits: Candidate visual-family association threshold ($\ge 84.38\%$ bit concordance). These pairs are treated as candidates for review/lineage corroboration, not confirmed duplicates. The empirical random-pair distribution is not a labelled validation set and does not provide a calibrated p-value.

---

## 2. Visual-Family Graph Construction

An undirected graph $G = (V, E)$ was constructed across the corpus:
- **Vertices ($V$):** Each vertex $v_i \in V$ represents a single physical radiograph ($|V| = 10,581$).
- **Edges ($E$):** An edge $(i, j) \in E$ is formed if and only if images $i$ and $j$ satisfy at least one of the following criteria:
  1. **Byte Identity:** $H_{\text{MD5}}(F_i) = H_{\text{MD5}}(F_j)$
  2. **Pixel Identity:** $H_{\text{Pixel}}(F_i) = H_{\text{Pixel}}(F_j)$
  3. **Lineage Stems:** Normalized filename stems match AND both images share the same diagnostic label.
  4. **Strict Perceptual Near-Duplicates:** Pairwise dihedral distance $\theta(i, j) \le 5$ bits AND both images share the same diagnostic label.
- **Cross-Class Isolation:** Candidate matches between opposite diagnostic labels were audited and excluded from graph edges to prevent discordant component merging.
- **Component Resolution:** Connected components $C_1, C_2, \dots, C_{657}$ were resolved using Union-Find with path compression. This yielded exactly 657 visual-family components covering all 10,581 images with 100% label purity.

---

## 3. HiGHS Mixed-Integer Linear Program (MILP)

Let $C_j$ be the $j$-th visual-family component ($j \in \{1, \dots, 657\}$), with $n_j$ total images, $f_j$ fractured images, and $m_j$ non-fractured images. Let binary decision variable $x_{j,s} \in \{0, 1\}$ indicate assignment of component $j$ to partition $s \in \{\text{train}, \text{val}, \text{test}\}$.

### Objective Function
Minimize weighted absolute deviations from exact integer partition targets:
$$\min \sum_{s \in \{\text{train}, \text{val}, \text{test}\}} \left( \lambda_{\text{frac}} |F_s - F_s^*| + \lambda_{\text{norm}} |M_s - M_s^*| \right)$$
where $F_s = \sum_{j=1}^{657} f_j x_{j,s}$ and $M_s = \sum_{j=1}^{657} m_j x_{j,s}$. Target split allocations:
- **Training ($s = \text{train}$):** 7,406 images ($F_{\text{train}}^* = 3,626$ fractured, $M_{\text{train}}^* = 3,780$ normal).
- **Validation ($s = \text{val}$):** 1,060 images ($F_{\text{val}}^* = 519$ fractured, $M_{\text{val}}^* = 541$ normal).
- **Test ($s = \text{test}$):** 2,115 images ($F_{\text{test}}^* = 1,036$ fractured, $M_{\text{test}}^* = 1,079$ normal).

### Constraints
1. **Component Atomic Integrity (Hard Constraint):**
   $$\sum_{s \in \{\text{train}, \text{val}, \text{test}\}} x_{j,s} = 1 \quad \forall j \in \{1, \dots, 657\}$$
2. **Binary Integrality:**
   $$x_{j,s} \in \{0, 1\} \quad \forall j \in \{1, \dots, 657\}, \; s \in \{\text{train}, \text{val}, \text{test}\}$$

The linear program was solved to exact optimality (0.00% MIP gap) using the HiGHS dual simplex / branch-and-bound solver, guaranteeing zero cross-partition leakage across all 657 visual families.
