# PageRank on the AS-level Internet graph

**Irene Sarrias Perez**

Internet and Networked Economy, MATT, ETSETB, UPC. Programming assignment, Project 3.4: PageRank on a non-web graph.

**Question.** Does PageRank tell us more than in-degree about which autonomous systems are central in CAIDA's graph of commercial relationships?

<!-- cell -->

## 0. Summary

- The CAIDA AS Relationships snapshot of 1 September 2026 gives 80,510 autonomous systems (ASes) and 884,790 directed edges. An edge points from a customer to its provider, and each peering link becomes one edge in each direction.
- PageRank is implemented from scratch with the power method on a sparse matrix. Dangling nodes (ASes with no out-link) redistribute their mass uniformly. The code is checked against exact fractions, a hand-derived fixture, and the lecture examples.
- At damping 0.85 the power method converges in 69 iterations to a residual below 1e-10. Only 4 of the 18 clique members are in the top 20, though 14 are in the top 100. The other 16 ASes in the top 20 have more peers than customers. Hurricane Electric is first, with 2,243 customers and 7,733 peers, and Valve is 11th without a single customer. With peering in the graph, a high PageRank means an AS is central in the graph of commercial agreements.
- PageRank and in-degree agree on 9 of the top 10, 44 of the top 50 and 86 of the top 100 ASes, so counting in-links finds almost the same names. The order differs more: Kendall tau-b is 0.735 on the top-1000 union. Over all ASes it is 0.977, but 70% of the ASes have no in-link and tie in both rankings; without them it is 0.864. In-degree overrates ASes whose in-links each pass on little rank, either because the sender links to more than a thousand others or because it is a small network with little rank of its own.
- Without peering links, 494 ASes have no out-link, all 18 clique members among them, and they hold 22.5% of the PageRank mass. The same solver handles it, but only 5 of the top 20 stay. Peering moves the ranking much more than the dangling treatment does; with uniform teleportation the treatments give the same vector.
- In the two extensions, CAIDA's customer cone agrees with the ranking without peering (tau-b 0.625) and hardly at all with the main one (0.095). The power method needs 25, 69 and 215 iterations at alpha 0.5, 0.85 and 0.99, and the top of the ranking moves with alpha.

<!-- cell -->

The notebook needs numpy, scipy, pandas and matplotlib, and nothing else outside the Python standard library. Tested with Python 3.11.2, NumPy 2.4.6, SciPy 1.17.1, pandas 2.3.3 and Matplotlib 3.11.2. The first run downloads two CAIDA files (3.4 MB) and checks their md5 sums; later runs use the local copy.

```python
from __future__ import annotations

import bz2
import hashlib
import os
import shutil
import time
import urllib.request
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Final, Iterable, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg
import scipy.stats
from scipy.sparse.csgraph import connected_components

pd.set_option("display.float_format", "{:.6g}".format)
pd.set_option("display.width", 120)
T0 = time.perf_counter()
```

<!-- cell -->

## 1. Problem and data

An autonomous system (AS) is a network under one administrative control: an Internet service provider, a university, a content company. ASes exchange traffic under commercial agreements of two kinds. In a **customer-provider** link the customer pays the provider for transit. In a **peer-to-peer** link two ASes exchange traffic between themselves and their customers, usually without payment.

The data is the CAIDA *AS Relationships* dataset (serial-1), snapshot 2026-09-01. It lists one relationship per line, inferred from BGP routing paths seen at many vantage points (Luckie et al., *AS Relationships, Customer Cones, and Validation*, IMC 2013). This is a non-web graph: the nodes are network operators, and the links are commercial agreements instead of hyperlinks between pages.

The cell below downloads the two files of the snapshot into `caida_data/`, next to this notebook, and checks their md5 sums. A file that is already there with the right sum is not downloaded again. A wrong sum stops the notebook with an error.

```python
DATA_DIR = Path("caida_data")
BASE_URL = "https://publicdata.caida.org/datasets/as-relationships/serial-1/"
SNAPSHOT_MD5 = {
    "20260901.as-rel.txt.bz2": "f4cba16613623eb1bc67355d1dc25213",
    "20260901.ppdc-ases.txt.bz2": "1c6b0c4c62a16d9bfa6c8fb75e6cd03d",
}


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    """md5 of a file, read in chunks so the whole file is never in memory."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def fetch_caida(data_dir: Path = DATA_DIR) -> dict[str, Path]:
    """Download the snapshot files that are missing and verify every md5.

    The download goes to a temporary name and is renamed only after the md5
    matches, so an interrupted or corrupted download never passes for a
    good file on the next run.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, expected in SNAPSHOT_MD5.items():
        path = data_dir / name
        if path.exists() and md5_of(path) == expected:
            print(f"{name}: already present, md5 OK")
        else:
            print(f"{name}: downloading")
            partial = path.with_name(name + ".part")
            with urllib.request.urlopen(BASE_URL + name, timeout=120) as response:
                with open(partial, "wb") as out:
                    shutil.copyfileobj(response, out)
            found = md5_of(partial)
            if found != expected:
                partial.unlink()
                raise RuntimeError(
                    f"{name}: md5 is {found}, expected {expected}. "
                    "The file at CAIDA has changed or the download is corrupt."
                )
            partial.replace(path)
            print(f"{name}: downloaded, md5 OK")
        paths[name] = path
    return paths


paths = fetch_caida()
AS_REL = paths["20260901.as-rel.txt.bz2"]
PPDC = paths["20260901.ppdc-ases.txt.bz2"]
for name, path in paths.items():
    print(f"{name}: {path.stat().st_size:,} bytes, md5 {md5_of(path)}")
```

The header of the file states what the data is and what was inferred. The first lines:

```python
header, data = [], []
with bz2.open(AS_REL, "rt", encoding="ascii") as handle:
    for line in handle:
        (header if line.startswith("#") else data).append(line.rstrip())
        if len(data) == 3:
            break
for line in header[:4]:
    print(line[:100])
print(f"... {len(header)} comment lines before the data, then one relationship per line:")
for line in data:
    print(line)
```

A relationship line is `provider|customer|-1` for a customer-provider link and `peer|peer|0` for a peering link.

<!-- cell -->

### Modelling the data as a directed graph

Some choices are facts from the data and some are decisions.

**Facts.** The nodes are the ASNs that appear in a relationship. A customer-provider line says who is the customer and who is the provider. A peer-to-peer line is symmetric. The header names an input clique of 18 transit-free ASes that the inference treats as the top of the hierarchy.

**Decisions.**

1. *Vote direction.* PageRank needs an edge to mean "endorses". I let a customer endorse its provider: the edge runs customer to provider, so rank flows up the hierarchy towards the networks that many others pay for transit.
2. *Peering links.* A peering link says nothing about who endorses whom. I either add an edge in each direction (`both`) or leave peering out (`none`). Every edge has the same weight, which is also a choice. The counts in section 5 show why this matters: most edges are peering edges, and without them 494 ASes have no out-link, the whole clique included. The decision is argued in section 5.
3. *Duplicates and self-loops* are removed and counted. Every AS that appears in a relationship is kept. The header also lists 28 IXP ASes (internet exchange points), but none of them appears in a relationship, so none is a node of the graph.

<!-- cell -->

## 2. Method

**From the graph to the Google matrix.** Number the $N$ ASes $1,\dots,N$. Let $A$ be the adjacency matrix, with $A_{ij}=1$ when $i$ links to $j$. The course builds PageRank in four steps, $A \to H \to S \to G$:

- $H$ divides each row of $A$ by its sum, so row $i$ spreads the vote of $i$ equally over its out-links. A dangling AS has a zero row.
- $S = H + \frac{1}{N}\, w\,\mathbf 1^T$, where $w_i = 1$ for dangling rows and 0 otherwise. A dangling AS now jumps to any AS with probability $1/N$, so every row of $S$ sums to 1.
- $G = \alpha S + (1-\alpha)\frac{1}{N}\mathbf 1\mathbf 1^T$. With probability $1-\alpha$ the surfer jumps to a uniformly random AS (teleportation).

PageRank is the column vector $\pi$ with $\pi^T = \pi^T G$ and $\pi^T\mathbf 1 = 1$. For $0<\alpha<1$ every entry of $G$ is positive, so $G$ is primitive. By the Perron-Frobenius theorem, $\pi$ exists, is unique and is strictly positive. This holds for any graph. The AS graph is not irreducible (section 5): without teleportation the stationary vector would still be unique, because there is one closed class and no dangling AS, but it would be zero on every AS outside that class. Here, teleportation is what gives those ASes a positive rank.

**The update that is actually computed.** $G$ would have $80{,}510^2 \approx 6.5\times10^9$ entries, against 884,790 non-zeros in $H$. So $G$ is never built. One step of the power method is

$$\pi^{(k+1)T} = \alpha\,\pi^{(k)T}H + \big(\alpha\,\pi^{(k)T}w + 1-\alpha\big)\frac{\mathbf 1^T}{N},$$

which costs one sparse product. In the code the matrix is stored transposed, because the step is $x \leftarrow \alpha P^T x + \dots$ and a CSR matrix-vector product is fastest on the stored matrix.

**Dangling treatment.** The term $\alpha\,\pi^T w$ is the mass sitting on dangling ASes, and it is spread uniformly. With uniform teleportation this gives the same vector as leaving $H$ substochastic, solving the linear system, and normalising the result to sum 1. Section 4 checks this on a fixture.

**Stopping rule.** Iterate until the residual, the L1 difference between successive iterates, is below $10^{-10}$: $\|\pi^{(k+1)}-\pi^{(k)}\|_1 < 10^{-10}$. Each step shrinks that difference by at least a factor $\alpha$, which gives about $\lceil \ln(10^{-10}) / \ln \alpha \rceil$ steps, 142 for $\alpha=0.85$. This is an estimate that ignores the size of the first difference. Section 9.2 shows that the actual counts are lower.

<!-- cell -->

## 3. Implementation

The cells in this section define everything the later sections use. The first one is the PageRank solver, the code of the update in section 2. The rest is support code: graph storage, reading the data, ranking metrics, graph structure and the dense course construction. It is shown in full but can be skipped on a first read. Nothing outside the Python standard library, NumPy, SciPy, pandas and matplotlib is used, and no PageRank routine comes from a library.

**Power iteration.** The state is a float64 vector, because the residual is compared with $10^{-10}$ and the vector holds values near $10^{-6}$. After the last step the code checks that the vector still sums to 1 and raises if it does not. A wrong dangling term loses or creates mass, and this check turns that into an error instead of a quietly wrong ranking. The loop is the update of section 2, line by line. `pt @ x` is the sparse product $\pi^{(k)T}H$, stored transposed: it moves rank along the links. `m` is the rank on dangling ASes, $\pi^{(k)T}w$, and `(alpha * m + (1.0 - alpha)) * v` is the uniform term: teleportation plus the redistributed dangling mass. `r` is the residual of the stopping rule, the L1 difference between successive iterates.

```inline
pagerank.power:pagerank_power
```

**Support: the solver's result and input check.** `PageRankResult` holds what `pagerank_power` returns, and `_as_distribution` checks the teleport vector.

```inline
pagerank.power:PageRankResult
pagerank.power:_as_distribution
```

**Support: graph storage.** The graph is stored as the transposed, row-normalised matrix $P^T$ in CSR form, because the power step multiplies by $P^T$. Out-degree and in-degree are kept as arrays, and a dangling node is one with out-degree 0. Duplicate edges are dropped, not summed into weights, and self-loops are removed. Both counts are kept.

```inline
pagerank.graph:DirectedGraph
pagerank.graph:from_edge_list
```

**Support: reading the data.** The parser keeps what the file says (relationship rows, the clique, the IXP list) and makes no modelling choice. `build_edge_list` is where the two decisions of section 1 live, as the parameters `peering` and `vote`. ASNs are mapped to node indices with a binary search on the sorted ASN array.

```inline
pagerank.caida:C2P
pagerank.caida:P2P
pagerank.caida:AsRelSnapshot
pagerank.caida:_open_text
pagerank.caida:read_as_rel
pagerank.caida:EdgeListBuild
pagerank.caida:index_of
pagerank.caida:build_edge_list
```

**Support: comparing rankings.** Ties are broken by node index, so a ranking is always a strict order and repeatable. Kendall's tau-b is used because in-degree is a small integer with many ties, and tau-b corrects for them.

```inline
pagerank.metrics:ranking
pagerank.metrics:rank_positions
pagerank.metrics:top_k_overlap
pagerank.metrics:kendall_tau
```

**Support: structure.** Strongly connected components tell which part of the graph is closed, meaning no edge leaves it, and which ASes are transient. This is used to describe the real graph and does not enter the PageRank computation.

```inline
pagerank.structure:GraphStructure
pagerank.structure:graph_structure
```

**Support: the course construction in dense form.** These five functions build $A$, $H$, $S$ and $G$ as dense matrices and take $\pi$ as the dominant left eigenvector of $G$. They are for small graphs only. They are used in section 4 to check the sparse solver against the definition.

```inline
pagerank.dense:adjacency_matrix
pagerank.dense:hyperlink_matrix
pagerank.dense:stochastic_matrix
pagerank.dense:google_matrix
pagerank.dense:pagerank_eigenvector
```

<!-- cell -->

## 4. Validation

A solver that returns a plausible vector can still be wrong. Four checks, each against an answer that does not come from the solver.

### 4.1 Toy graph against exact fractions

Four nodes, five edges, $\alpha = 17/20$, with no dangling node. The exact PageRank was solved in rational arithmetic, so each entry is a fraction. `ALPHA` is kept as a `Fraction` in this section so that the exact answer and the solver use the same damping.

```constants
ALPHA
TOY_EDGES
TOY_N
TOY_PAGERANK_EXACT
```

```python
toy = from_edge_list(TOY_EDGES, TOY_N)
toy_result = pagerank_power(toy, alpha=float(ALPHA), tol=1e-14, max_iter=5000)
toy_exact = np.array([float(p) for p in TOY_PAGERANK_EXACT])
print(f"iterations                  {toy_result.iterations}")
print(f"exact fractions sum to 1:   {sum(TOY_PAGERANK_EXACT) == 1}")
print(f"max |solver - exact|        {np.abs(toy_result.vector - toy_exact).max():.2e}")
assert np.abs(toy_result.vector - toy_exact).max() < 1e-12
```

### 4.2 A graph with a dangling node

The second fixture has four nodes and edges $0\to1$, $0\to2$, $1\to2$, $1\to3$, $2\to3$. Node 3 has no out-link, so it is dangling. Node 0 has no in-link, so it receives only the share that every node gets: teleportation plus its part of node 3's redistributed mass. Its PageRank is derived by hand from the repaired matrix $S$ at $\alpha=17/20$ with uniform teleportation.

**Derivation by hand.** In the repaired matrix $S$, node 3 sends a quarter of its rank to each of the four nodes. Every node therefore gets the same base share $k$: its teleportation share plus its quarter of node 3's rank.

$$k = \frac{1-\alpha}{4} + \alpha\,\frac{p_3}{4} = \frac{3}{80} + \frac{17}{80}\,p_3 .$$

On top of $k$, a node receives the rank of each in-neighbour divided by that neighbour's out-degree:

$$p_0 = k, \qquad p_1 = k + \alpha\,\frac{p_0}{2}, \qquad p_2 = k + \alpha\left(\frac{p_0}{2} + \frac{p_1}{2}\right), \qquad p_3 = k + \alpha\left(\frac{p_1}{2} + p_2\right).$$

I did not solve for $k$ first. Going down the chain, I wrote each $p_i$ as a multiple of $k$:

$$p_0 = k, \qquad p_1 = \tfrac{57}{40}\,k, \qquad p_2 = \tfrac{3249}{1600}\,k, \qquad p_3 = \tfrac{106613}{32000}\,k .$$

The four add up to 1, so $k = 32000/249193$ and

$$p = \frac{(32000,\ 45600,\ 64980,\ 106613)}{249193} \approx (0.128,\ 0.183,\ 0.261,\ 0.428).$$

The equation for $k$ played no part in finding it, which makes it a free check: putting $p_3$ back in gives exactly $32000/249193$. Node 0 has no in-link and gets only the base share, so it ranks last. Node 3 ranks first because it collects all of node 2's rank and half of node 1's.

The cell below runs the solver on the fixture and compares it with the hand-derived exact vector. It also checks the claim of section 2 numerically: repairing the dangling row, and leaving the matrix substochastic and normalising the solution at the end, give the same vector.

```constants
DANGLING_EDGES
DANGLING_N
DANGLING_PAGERANK_EXACT
```

```python
dangling_graph = from_edge_list(DANGLING_EDGES, DANGLING_N)
print(f"dangling nodes in the fixture: {np.flatnonzero(dangling_graph.dangling).tolist()}")
dangling_result = pagerank_power(dangling_graph, alpha=float(ALPHA), tol=1e-14, max_iter=5000)
v_sparse = dangling_result.vector

# Convention 1: repair the matrix (S), build G, take the eigenvector.
h = hyperlink_matrix(adjacency_matrix(DANGLING_EDGES, DANGLING_N))
v_repaired = pagerank_eigenvector(google_matrix(stochastic_matrix(h), float(ALPHA)))

# Convention 2: keep H substochastic, solve z = (1-a) v + a H^T z, normalise.
n_fix = DANGLING_N
z = np.linalg.solve(
    np.eye(n_fix) - float(ALPHA) * h.T, (1 - float(ALPHA)) * np.full(n_fix, 1 / n_fix)
)
v_normalised = z / z.sum()

print(f"vector from the solver           {np.round(v_sparse, 6)}")
print(f"sum                              {v_sparse.sum():.12f}")
print(f"mass lost before normalising     {1 - z.sum():.4f}")
print(f"max |solver - repaired matrix|   {np.abs(v_sparse - v_repaired).max():.2e}")
print(f"max |solver - normalised solve|  {np.abs(v_sparse - v_normalised).max():.2e}")
assert np.abs(v_sparse - v_repaired).max() < 1e-12
assert np.abs(v_sparse - v_normalised).max() < 1e-12

exact = np.array([float(p) for p in DANGLING_PAGERANK_EXACT])
print(f"max |solver - hand-derived|      {np.abs(v_sparse - exact).max():.2e}")
assert np.abs(v_sparse - exact).max() < 1e-12
```

### 4.3 Examples from the lecture

The lecture gives a five-node graph at $\alpha=0.85$ with the printed result $(0.1219, 0.1219, 0.1737, 0.2475, 0.3350)$. Node V (index 0) is dangling. The table shows the printed values, the sparse solver, and the dense eigenvector of $G$.

```python
FIVE_EDGES = [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4), (4, 0), (4, 1), (4, 2), (4, 3)]
FIVE_N = 5
FIVE_PRINTED = np.array([0.1219, 0.1219, 0.1737, 0.2475, 0.3350])

five_sparse = pagerank_power(
    from_edge_list(FIVE_EDGES, FIVE_N), alpha=0.85, tol=1e-14, max_iter=5000
).vector
five_dense = pagerank_eigenvector(
    google_matrix(
        stochastic_matrix(hyperlink_matrix(adjacency_matrix(FIVE_EDGES, FIVE_N))), 0.85
    )
)
five_table = pd.DataFrame(
    {"printed": FIVE_PRINTED, "sparse solver": five_sparse, "dense eigenvector": five_dense},
    index=list("VWXYZ"),
)
print(five_table.round(4))
print(f"max |sparse - dense|   {np.abs(five_sparse - five_dense).max():.2e}")
print(f"max |sparse - printed| {np.abs(five_sparse - FIVE_PRINTED).max():.2e} (the slide prints 4 decimals)")
assert np.abs(five_sparse - five_dense).max() < 1e-12
assert np.abs(five_sparse - FIVE_PRINTED).max() < 5e-5
```

The lecture's second example has no teleportation and four nodes W, X, Y, Z. The graph is strongly connected, so with $\alpha=1$ the matrix $S$ has a unique stationary vector, here exactly $(4,6,9,12)/31$. The sparse solver rejects $\alpha=1$, so the dense construction is used. The example also shows why in-degree is not PageRank: Y has the largest in-degree, Z has the largest PageRank.

```python
FOUR_EDGES = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3), (3, 0), (3, 1), (3, 2)]
FOUR_EXACT = (Fraction(4, 31), Fraction(6, 31), Fraction(9, 31), Fraction(12, 31))

four_dense = pagerank_eigenvector(
    google_matrix(stochastic_matrix(hyperlink_matrix(adjacency_matrix(FOUR_EDGES, 4))), 1.0)
)
four_in_degree = from_edge_list(FOUR_EDGES, 4).in_degree
print(f"max |dense - exact|   {np.abs(four_dense - np.array([float(p) for p in FOUR_EXACT])).max():.2e}")
print(f"in-degree             {dict(zip('WXYZ', four_in_degree.tolist()))}  -> leader {'WXYZ'[int(four_in_degree.argmax())]}")
print(f"PageRank              {dict(zip('WXYZ', np.round(four_dense, 4).tolist()))}  -> leader {'WXYZ'[int(four_dense.argmax())]}")
assert np.abs(four_dense - np.array([float(p) for p in FOUR_EXACT])).max() < 1e-12
```

<!-- cell -->

### What the validation established

The sparse power method matches exact fractions on the toy graph, matches the two dangling conventions to rounding error on the fixture, and reproduces the lecture's printed values. The dense construction of the course and the sparse solver agree. The solver can now be applied to the real graph.

<!-- cell -->

## 5. The real graph

The snapshot is read and turned into the primary graph: peering `both`, vote customer to provider, all ASes kept.

```python
snapshot = read_as_rel(AS_REL)
print(f"relationship lines     {len(snapshot.relationships):,}")
print(f"  customer-provider    {snapshot.n_c2p:,}")
print(f"  peer-to-peer         {snapshot.n_p2p:,}")
print(f"input clique           {len(snapshot.clique)} ASes: {list(snapshot.clique)}")
print(f"IXP ASes in header     {len(snapshot.ixp_asns)}")

build = build_edge_list(snapshot, peering="both", vote="customer_to_provider")
graph = from_edge_list(build.edges, build.n)
peering_share = 2 * build.n_p2p_used / graph.n_edges
print()
print(f"primary graph: {graph.n:,} nodes, {graph.n_edges:,} edges")
print(f"duplicate edges dropped {graph.n_duplicates_dropped}, self-loops dropped {graph.n_self_loops_dropped}")
print(f"dangling nodes          {int(graph.dangling.sum())}")
print(f"share of edges that come from peering links: {peering_share:.1%}")
assert graph.n == 80510 and graph.n_edges == 884790
assert int(graph.dangling.sum()) == 0
```

The peering decision matters because peering supplies most of the edges. Under `none` the graph keeps only the customer-provider edges, and the ASes that have no provider have nowhere to send their vote:

```python
build_none = build_edge_list(snapshot, peering="none", vote="customer_to_provider")
graph_none = from_edge_list(build_none.edges, build_none.n)
assert np.array_equal(build_none.asns, build.asns)  # same node indices

clique_nodes = index_of(build.asns, np.array(snapshot.clique))
print(f"peering none: {graph_none.n_edges:,} edges, {int(graph_none.dangling.sum())} dangling nodes")
print(f"clique members among the dangling nodes: {int(graph_none.dangling[clique_nodes].sum())} of {len(clique_nodes)}")
assert int(graph_none.dangling.sum()) == 494
```

**Modelling decision: peering in both directions.** The main results use `peering="both"`, and `none` is kept as a sensitivity check in section 8. I considered `none`, because "who pays whom" is the cleanest economic reading of a vote. Two things in the data made me drop it. First, peering is most of the data: 358,942 of the 525,848 relationships in the file (68%), which become 81% of the directed edges because each gives two. A peering link is an agreement between equals and carries traffic both ways, so an edge in each direction is the closest I can get to reading it as a vote. Second, the counts above show what happens without it: all 18 clique members are left with no out-link. They are the networks at the top of the hierarchy, and their rank would be spread evenly over every AS instead of passed along any link. Together with the other 476 ASes left without out-links, they hold 22.5% of the total (section 8). Without peering the ranking also ends up closer to CAIDA's customer cone (section 9.1), which already exists. With peering, PageRank says something the cone does not: how central an AS is in the interconnection graph as a whole.

**Damping factor.** I use $\alpha = 0.85$, the value of the original PageRank paper and of the lecture. At that value a surfer follows $\alpha/(1-\alpha) \approx 5.7$ links on average before jumping, which is enough for rank to move up and across the hierarchy. Both ends of the range trade something away. At $\alpha = 0.5$ every step is a random jump half of the time, so the links carry less weight. At $\alpha = 0.99$ the closed class described below holds 99% of the mass, the other 60,000 ASes end up close to zero, and the power method needs three times as many iterations (section 9.2). The value still matters: compared with 0.85, the order of the top ASes changes at both ends (Kendall tau-b about 0.55 and 0.64), so I report that sensitivity in section 9.2 instead of treating 0.85 as neutral.

**Reducibility.** A random surfer without teleportation would eventually be stuck in a closed class, a set of ASes with no edge leaving it. The strongly connected components show how the primary graph is built.

```python
structure = graph_structure(graph)
transient = structure.transient_mask
print(f"weakly connected components      {structure.n_weak_components}")
print(f"strongly connected components    {structure.n_strong_components:,}")
print(f"closed classes                   {structure.n_closed_classes}")
print(f"size of the largest closed class {structure.largest_closed_class_size:,}")
print(f"transient ASes                   {int(transient.sum()):,} of {graph.n:,}")
assert structure.n_closed_classes == 1 and structure.largest_closed_class_size == 20401
```

The graph is connected as an undirected graph, but it is not strongly connected: there is one closed class, and the other ASes are transient. Without teleportation, all the mass would end up inside the closed class and every transient AS would get 0. Teleportation is what gives them rank.

**Degree distribution.** In-degree and out-degree, as complementary cumulative distributions on log-log axes. Both are heavy-tailed: the median in-degree is 0 and the median out-degree is 2, while a few ASes have thousands of links.

```python
def ccdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Points (x, P(X >= x)) of the empirical survival function."""
    ordered = np.sort(values)
    unique, first = np.unique(ordered, return_index=True)
    return unique, 1.0 - first / ordered.size


fig, ax = plt.subplots(figsize=(6.5, 4.5))
for degree, label in ((graph.in_degree, "in-degree"), (graph.out_degree, "out-degree")):
    x, y = ccdf(degree[degree > 0])
    ax.loglog(x, y, ".", markersize=4, label=label)
ax.set_xlabel("degree d")
ax.set_ylabel("share of ASes (degree >= 1) with degree >= d")
ax.set_title("Degree distribution of the AS graph (peering both)")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
print(f"max in-degree {int(graph.in_degree.max()):,}, max out-degree {int(graph.out_degree.max()):,}")
print(f"median in-degree {int(np.median(graph.in_degree))}, median out-degree {int(np.median(graph.out_degree))}")
```

<!-- cell -->

## 6. Results: the ranking

PageRank at $\alpha=0.85$, to a residual below $10^{-10}$.

```python
ALPHA_MAIN = 0.85
TOL = 1e-10

result = pagerank_power(graph, alpha=ALPHA_MAIN, tol=TOL)
pr = result.vector
print(f"iterations      {result.iterations}")
print(f"converged       {result.converged}")
print(f"final residual  {result.residuals[-1]:.2e}")
print(f"sum of vector   {pr.sum():.15f}")
print(f"min / max       {pr.min():.2e} / {pr.max():.2e}  (uniform would be {1 / graph.n:.2e})")
assert result.converged and abs(pr.sum() - 1) < 1e-12
```

Names and peering policies come from PeeringDB (AS 721 from ARIN RDAP), retrieved on 2026-11-23. This data is self-reported by the networks and current as of that date, not as of the snapshot date. An AS without an entry gets an empty name and policy.

```python
AS_NAMES = {
    174: ("Cogent Communications, Inc.", "No"),
    209: ("Lumen AS209", "No"),
    286: ("GTT Communications (AS286)", "Restrictive"),
    701: ("Verizon", "Restrictive"),
    721: ("US Department of Defense (DNIC)", ""),
    1000: ("LINK AMERICAN", "Open"),
    1239: ("Sprint - AS1239", "Selective"),
    1299: ("Arelion (Twelve99)", "Restrictive"),
    2527: ("Sony Network Communications", "Selective"),
    2828: ("XO Communications", "Selective"),
    2914: ("NTT Global IP Network", "Restrictive"),
    3257: ("GTT Communications (AS3257)", "Restrictive"),
    3320: ("Deutsche Telekom", "Restrictive"),
    3356: ("Lumen AS3356", "Restrictive"),
    3491: ("PCCW Global", "Restrictive"),
    5511: ("Orange", "Restrictive"),
    6057: ("ANTEL", "Open"),
    6169: ("Kentik Technologies", "Selective"),
    6453: ("TATA Communications Ltd", "Restrictive"),
    6461: ("Zayo", "Restrictive"),
    6762: ("Telecom Italia Sparkle", "Restrictive"),
    6830: ("Liberty Global", "Restrictive"),
    6939: ("Hurricane Electric", "Open"),
    7018: ("AT&T US - 7018", "Selective"),
    7195: ("EdgeUno", "Selective"),
    7713: ("Telekomunikasi Indonesia Int (TELIN)", "Restrictive"),
    12880: ("TIC AS12880", "Selective"),
    12956: ("Telxius Cable", "Selective"),
    14103: ("ACD.net", "Open"),
    14537: ("Continent 8 Technologies", "Open"),
    16344: ("Information Services", "Open"),
    23487: ("CONECEL", "Selective"),
    24482: ("SG.GS", "Open"),
    25374: ("ESCOM", "Open"),
    32437: ("Edge Connect", "Open"),
    32590: ("Valve Corporation", "Selective"),
    33651: ("Comcast - SFBA", "Restrictive"),
    33667: ("Comcast - Central California", "Restrictive"),
    35280: ("F5 Inc.", "Selective"),
    36874: ("Cybersmart Ltd", "Open"),
    37721: ("Virtual Technologies and Solutions", "Open"),
    39120: ("Convergenze S.p.A.SB", "Open"),
    49544: ("i3D.net", "Selective"),
    64123: ("Dodolink Internacional SRL", "Selective"),
    132337: ("Axclusive", "Open"),
    133095: ("PUSAT FIBER INDONESIA - NAP", "Open"),
    137409: ("Global Secure Layer", "Open"),
    197000: ("RIPE NCC Authoritative DNS", "Open"),
    199524: ("Gcore", "Selective"),
    206014: ("RdemSystems", "Open"),
    262259: ("Starnetworks", "Open"),
    264409: ("Huge Networks / Grupo YAX", "Selective"),
    269194: ("ST1 INTERNET", "Open"),
}
```

The top 20, with the name and peering policy of each AS and the facts about it taken from the snapshot: how many customers, providers and peers it has, and whether it is in the clique.

```python
rel = snapshot.relationships
c2p_rows = rel[rel[:, 2] == C2P]
p2p_rows = rel[rel[:, 2] == P2P]


def count_per_node(asn_column: np.ndarray) -> np.ndarray:
    """How many times each node's ASN appears in a column of ASNs."""
    counts = pd.Series(asn_column).value_counts()
    return counts.reindex(build.asns, fill_value=0).to_numpy()


n_customers = count_per_node(c2p_rows[:, 0])  # as1 is the provider
n_providers = count_per_node(c2p_rows[:, 1])  # as2 is the customer
n_peers = count_per_node(np.concatenate([p2p_rows[:, 0], p2p_rows[:, 1]]))
is_clique = np.zeros(graph.n, dtype=bool)
is_clique[clique_nodes] = True

in_degree = graph.in_degree.astype(np.float64)
pr_rank = rank_positions(pr)
in_rank = rank_positions(in_degree)
order_pr = ranking(pr)


def as_row(node: int) -> dict:
    return {
        "rank": int(pr_rank[node]),
        "ASN": int(build.asns[node]),
        "name": AS_NAMES.get(int(build.asns[node]), ("", ""))[0],
        "peering policy": AS_NAMES.get(int(build.asns[node]), ("", ""))[1],
        "PageRank": float(pr[node]),
        "in-degree": int(graph.in_degree[node]),
        "in-degree rank": int(in_rank[node]),
        "out-degree": int(graph.out_degree[node]),
        "customers": int(n_customers[node]),
        "providers": int(n_providers[node]),
        "peers": int(n_peers[node]),
        "clique": "yes" if is_clique[node] else "no",
    }


top20 = pd.DataFrame([as_row(int(node)) for node in order_pr[:20]])
top20
```

The PageRank values are spread over more than three orders of magnitude. The smallest value, 1.9e-6, equals $(1-\alpha)/N$, the share an AS gets from teleportation alone, which is what an AS with no in-link receives.

```python
fig, ax = plt.subplots(figsize=(6.5, 4.5))
x, y = ccdf(pr)
ax.loglog(x, y, ".", markersize=4)
ax.axvline(1 / graph.n, color="gray", linestyle=":", label="uniform value 1/N")
ax.set_xlabel("PageRank p")
ax.set_ylabel("share of ASes with PageRank >= p")
ax.set_title("Distribution of PageRank (alpha 0.85)")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
```

Facts about the top of the ranking, as numbers only:

```python
top20_nodes = order_pr[:20]
hubs = int((n_peers[top20_nodes] > n_customers[top20_nodes]).sum())
print(f"top 20: {int(is_clique[top20_nodes].sum())} are clique members")
print(f"top 20: {hubs} have more peers than customers")
print(f"top 20: median customers {int(np.median(n_customers[top20_nodes]))}, median peers {int(np.median(n_peers[top20_nodes]))}, median providers {int(np.median(n_providers[top20_nodes]))}")
print(f"top 20: hold {pr[top20_nodes].sum():.1%} of the total PageRank")
clique_ranks = np.sort(pr_rank[clique_nodes])
print(f"clique members in the top 100: {int((clique_ranks <= 100).sum())} of {len(clique_nodes)}")
print(f"worst-placed clique member: rank {int(clique_ranks[-1])}")
print()
per_link = pr / graph.out_degree  # rank an AS sends along each out-link, before damping
for node in top20_nodes[is_clique[top20_nodes]]:
    asn = int(build.asns[node])
    from_customers = per_link[index_of(build.asns, c2p_rows[c2p_rows[:, 0] == asn, 1])].sum()
    peers = np.concatenate([p2p_rows[p2p_rows[:, 0] == asn, 1], p2p_rows[p2p_rows[:, 1] == asn, 0]])
    from_peers = per_link[index_of(build.asns, peers)].sum()
    print(f"AS{asn} (clique): {from_customers / (from_customers + from_peers):.0%} of the rank arriving along links comes from customers")
policies = [AS_NAMES.get(int(build.asns[node]), ("", ""))[1] for node in top20_nodes if n_peers[node] > n_customers[node]]
print(f"peering policies of the {len(policies)} with more peers than customers: {pd.Series(policies).value_counts().to_dict()}")
```

**What the top of the ranking says.** I expected the top 20 to be the clique, the 18 networks at the top of the transit hierarchy. Only 4 of them made it: Lumen (AS3356), Cogent (AS174), Arelion (AS1299) and Zayo (AS6461). These four look like large transit providers. Each has between 2,400 and 6,500 customers and few peers (under 100, except Zayo with 409), and in PeeringDB their peering policy is restrictive or "No". Most of the rank that reaches them along links comes from their customers.

The other 16 have more peers than customers, most of them by a lot. SG.GS (AS24482, rank 2) has 59 customers and 9,779 peers. Valve (AS32590) is a game company with no customers at all, and it still ranks 11th on 5,159 peers, which surprised me more than anything else in the table. In PeeringDB, three of the 16 are content networks (Valve, F5 and Gcore) and nine are network service providers; the type is not in the table above. They peer widely: 9 declare an open policy, 6 a selective one and 1 a restrictive one. Since I model a peering session as a link in each direction, each session is a vote, and 5,000 peers mean 5,000 votes.

Hurricane Electric (AS6939) is first because it has both: 2,243 customers and 7,733 peers, with an open policy.

The clique is not far behind, with 14 of its 18 members in the top 100. AS2828 is the odd one, at rank 231. In this snapshot it has only 2 customers (section 8 looks at it under both conventions).

What PageRank measures here is how well connected an AS is through its agreements, with each link weighted by the rank of the AS it comes from and split among that AS's out-links. Every link counts the same, whether it carries a terabit or almost nothing, so this is not a traffic measure. The customer cone counts the networks below an AS, which is a different thing, and section 9.1 shows the two barely agree once peering is in the graph (tau-b 0.095 on the top-1000 union). If I wanted to know who sells transit to the most networks, I would look at the cone and the clique. PageRank answers another question, which networks sit at the centre of the interconnection graph, and its answer is the networks that peer most widely, Hurricane Electric first.

<!-- cell -->

## 7. PageRank versus in-degree

In-degree counts the in-links of an AS. PageRank counts them too, but weights each by the rank of the sender and divides it by the sender's out-degree. The two are close on this graph, so the disagreements are the informative part.

**The finding.** PageRank and in-degree put nine of the same networks in the top ten, but agreement on the ordering drops to a Kendall tau-b of 0.735 across the union of their top 1,000.

The two top 10 lists side by side:

```python
def label(node: int) -> str:
    asn = int(build.asns[node])
    return f"{AS_NAMES.get(asn, ('', ''))[0]} (AS{asn})"


pd.DataFrame(
    {
        "by PageRank": [label(node) for node in order_pr[:10]],
        "by in-degree": [label(node) for node in ranking(in_degree)[:10]],
    },
    index=range(1, 11),
)
```

**A worked example: AS721.** The US Department of Defense network has 3 in-links. In-degree puts it 12,867th; PageRank puts it 582nd. The cell below lists its three senders. AS27064 has one out-link, so all the rank it passes along links goes to AS721; the other two have two out-links each and send it half. The last column is that share, $\pi_j / d_j^{\text{out}}$, before the damping factor multiplies it. For contrast the cell also shows AS33667 (Comcast, Central California), the AS that in-degree ranks most above PageRank within the union of the two top 1,000 lists. It has 142 in-links, mostly from small networks with no in-link of their own and little rank to give. Its 142 votes together deliver less than AS721's three.

```python
transpose = graph.transpose.tocsr()  # row `node` lists the in-neighbours of `node`


def senders(asn: int) -> pd.DataFrame:
    """The in-neighbours of an AS and the share of its rank each of them sends to it."""
    node = int(index_of(build.asns, np.array([asn]))[0])
    tails = transpose.indices[transpose.indptr[node] : transpose.indptr[node + 1]]
    return pd.DataFrame(
        {
            "sender": [f"AS{int(build.asns[t])}" for t in tails],
            "sender rank": pr_rank[tails],
            "sender out-links": graph.out_degree[tails],
            "sender in-links": in_degree[tails].astype(int),
            "share sent (before damping)": pr[tails] / graph.out_degree[tails],
        }
    )


for asn in (721, 33667):
    node = int(index_of(build.asns, np.array([asn]))[0])
    sent = senders(asn)
    print(f"AS{asn}: {int(in_degree[node])} in-links, PageRank rank {int(pr_rank[node]):,}, in-degree rank {int(in_rank[node]):,}")
    share = sent["share sent (before damping)"]
    print(f"  share sent (before damping): total {share.sum():.1e}, median per in-link {share.median():.1e}")
    print(f"  senders with no in-link of their own: {int((sent['sender in-links'] == 0).sum())} of {len(sent)}")
with pd.option_context("display.float_format", "{:.1e}".format):
    display(senders(721))
```

**The evidence.** The rest of this section gives the numbers behind the finding. The top-k overlap measures whether the two rankings pick the same networks, Kendall tau-b whether they put a given set of networks in the same order, and the table of disagreements shows how much rank each in-link brings.

```python
union_top = np.union1d(order_pr[:1000], ranking(in_degree)[:1000])
comparison = pd.DataFrame(
    {
        "value": {
            "top-10 overlap": top_k_overlap(pr, in_degree, 10),
            "top-50 overlap": top_k_overlap(pr, in_degree, 50),
            "top-100 overlap": top_k_overlap(pr, in_degree, 100),
            "Kendall tau-b, all ASes": kendall_tau(pr, in_degree),
            "Kendall tau-b, top-1000 union": kendall_tau(pr, in_degree, subset=union_top),
        }
    }
)
comparison.round(3)
```

Many ASes have no in-link at all. Their PageRank is the teleportation share alone, so they tie at the bottom of both rankings, below every AS with an in-link. Every pair made of one of them and an AS with an in-link is therefore concordant, which raises the tau-b over all ASes, so the cell below repeats it without them. It also prints tau-b for other sizes of the union.

```python
has_in_link = in_degree > 0
print(f"ASes with no in-link: {int((~has_in_link).sum()):,} ({(~has_in_link).mean():.0%})")
print(f"Kendall tau-b, ASes with an in-link: {kendall_tau(pr, in_degree, subset=has_in_link):.3f}")
for k in (100, 1000, 5000):
    union_k = np.union1d(order_pr[:k], ranking(in_degree)[:k])
    print(f"Kendall tau-b, top-{k} union: {kendall_tau(pr, in_degree, subset=union_k):.3f}")
```

```python
mask = in_degree >= 1
fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.scatter(in_degree[mask], pr[mask], s=4, alpha=0.25, label="AS")
ax.scatter(in_degree[is_clique], pr[is_clique], s=28, color="crimson", label="clique member")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("in-degree")
ax.set_ylabel("PageRank")
ax.set_title("PageRank against in-degree (peering both)")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()
```

**Why the two are so close.** On an undirected graph a random walk without teleportation visits each node in proportion to its degree, and PageRank stays close to that. With peering modelled as an edge in each direction, 81% of the edges come in pairs, so the graph is nearly symmetric: across ASes, in-degree and out-degree have a correlation of 0.94. Part of the agreement is therefore a consequence of the modelling decision, not only of the network. The cell below runs the same comparison on the graph without peering, where an edge only says who pays whom.

```python
print(f"correlation of in-degree and out-degree, peering both: {np.corrcoef(graph.in_degree, graph.out_degree)[0, 1]:.2f}")
result_none = pagerank_power(graph_none, alpha=ALPHA_MAIN, tol=TOL)  # also used in section 8
pr_none = result_none.vector
in_degree_none = graph_none.in_degree.astype(np.float64)
agreement = []
for name, scores, degrees in (("peering both", pr, in_degree), ("peering none", pr_none, in_degree_none)):
    union_graph = np.union1d(ranking(scores)[:1000], ranking(degrees)[:1000])
    agreement.append(
        {
            "graph": name,
            "top-10 overlap": top_k_overlap(scores, degrees, 10),
            "top-100 overlap": top_k_overlap(scores, degrees, 100),
            "tau-b, top-1000 union": kendall_tau(scores, degrees, subset=union_graph),
        }
    )
pd.DataFrame(agreement).round(3)
```

Without peering, PageRank and in-degree share 7 of the top 10 and 73 of the top 100, and tau-b on the top-1000 union drops from 0.735 to 0.592. PageRank departs further from in-degree when the graph keeps only the hierarchy.

**Where they disagree.** The comparison is restricted to the 1000 best ASes by either measure, so that it is between networks that matter to at least one of them. For each AS the table gives the shift in rank and what its in-neighbours look like. The last column is the average share that one in-link sends, the term $\pi_j / d_j^{\text{out}}$ of the update before damping, averaged over the in-neighbours $j$.

```python
def in_link_contribution(node: int) -> float:
    """Average of pr[j] / out_degree[j] over the in-neighbours j of `node`."""
    tails = transpose.indices[transpose.indptr[node] : transpose.indptr[node + 1]]
    return float((pr[tails] / graph.out_degree[tails]).mean())


shift = pr_rank - in_rank  # negative: PageRank ranks the AS better than in-degree does


def disagreements(candidates: np.ndarray, direction: str, k: int = 10) -> pd.DataFrame:
    chosen = sorted(candidates.tolist(), key=lambda node: (-abs(int(shift[node])), node))[:k]
    rows = []
    for node in chosen:
        row = as_row(node)
        row["rank shift"] = abs(int(shift[node]))
        row["share per in-link (before damping)"] = in_link_contribution(node)
        row["better by"] = direction
        rows.append(row)
    return pd.DataFrame(rows)


higher_pr = disagreements(union_top[shift[union_top] < 0], "PageRank")
higher_in = disagreements(union_top[shift[union_top] > 0], "in-degree")
pd.concat([higher_pr, higher_in], ignore_index=True)[
    ["better by", "ASN", "name", "peering policy", "rank", "in-degree rank", "rank shift", "in-degree", "peers", "customers", "share per in-link (before damping)"]
]
```

**Vote dilution.** An in-link from a large AS with many out-links delivers little, because the sender splits its rank over all its out-links. An AS can have a high in-degree and still receive little rank if its in-links come from senders that are small or that link to many others.

```python
column = "share per in-link (before damping)"
print(f"median share per in-link, ASes that PageRank ranks higher: {higher_pr[column].median():.2e}")
print(f"median share per in-link, ASes that in-degree ranks higher: {higher_in[column].median():.2e}")
```

The cell below checks the two causes named in the summary and the conclusions, for the ten ASes that in-degree ranks most above PageRank: how many of their in-links come from senders with more than 1,000 out-links, and how many from their own customers.

```python
def sender_profile(asn: int) -> dict:
    """Where the in-links of an AS come from."""
    node = int(index_of(build.asns, np.array([asn]))[0])
    tails = transpose.indices[transpose.indptr[node] : transpose.indptr[node + 1]]
    customers = c2p_rows[c2p_rows[:, 0] == asn, 1]
    return {
        "ASN": asn,
        "in-links": int(tails.size),
        "from senders with over 1,000 out-links": float((graph.out_degree[tails] > 1000).mean()),
        "from its own customers": float(np.isin(build.asns[tails], customers).mean()),
    }


profiles = pd.DataFrame([sender_profile(int(asn)) for asn in higher_in["ASN"]])
diluted = profiles["from senders with over 1,000 out-links"] >= 0.5
fed_by_customers = profiles["from its own customers"] > 0.5
print(f"median in-links: {profiles['in-links'].median():.0f}")
print(f"half or more of the in-links from senders with over 1,000 out-links: {int(diluted.sum())} of {len(profiles)}")
print(f"most of the in-links from the AS's own customers: {int(fed_by_customers.sum())} of {len(profiles)}")
assert (diluted ^ fed_by_customers).all()  # each AS has exactly one of the two causes
profiles.round(2)
```

<!-- cell -->

### What the comparison established

On this graph PageRank and in-degree give almost the same top of the ranking, and they differ on a small set of ASes. The ASes that PageRank puts higher get more rank from each in-link than the ASes that in-degree puts higher.

<!-- cell -->

## 8. Dangling nodes on the real graph

Under the primary graph no AS is dangling, so the dangling term of the solver is inactive there. It becomes active when peering links are left out. Section 7 already ran the same solver on that graph, without change; this section looks at its dangling nodes.

```python
dangling_mass = float(pr_none[graph_none.dangling].sum())
print(f"iterations                      {result_none.iterations}")
print(f"final residual                  {result_none.residuals[-1]:.2e}")
print(f"sum of vector                   {pr_none.sum():.15f}")
print(f"dangling ASes                   {int(graph_none.dangling.sum())}")
print(f"PageRank mass on dangling ASes  {dangling_mass:.4f}")
print(f"clique members that dangle      {int(graph_none.dangling[clique_nodes].sum())} of {len(clique_nodes)}")
print()
for k in (10, 20, 50, 100):
    overlap = top_k_overlap(pr, pr_none, k)
    print(f"top-{k:<3d} overlap, both vs none: {overlap:.2f} ({round(overlap * k)} of {k})")
print(f"Kendall tau-b, both vs none: {kendall_tau(pr, pr_none):.3f}")
assert result_none.converged and abs(pr_none.sum() - 1) < 1e-12
```

Without peering, the clique is among the ASes with no out-link, and the top of the ranking changes a lot: the top-20 overlap between the two conventions is only 0.25. This is where having a dangling treatment matters on real data. The mass of the dangling ASes is not lost: it is spread uniformly over all ASes at every step, and the vector still sums to 1. Leaving the matrix substochastic and normalising at the end gives the same vector here too:

```python
system = (sp.identity(graph_none.n) - ALPHA_MAIN * graph_none.transpose).tocsc()
z_none = scipy.sparse.linalg.spsolve(system, np.full(graph_none.n, (1 - ALPHA_MAIN) / graph_none.n))
l1_gap = np.abs(z_none / z_none.sum() - pr_none).sum()
print(f"L1 difference, normalised solve vs solver: {l1_gap:.1e}")
assert l1_gap < 1e-9
```

```python
rank_none = rank_positions(pr_none)
pd.DataFrame(
    {
        "ASN": build.asns[clique_nodes],
        "name": [AS_NAMES.get(int(a), ("", ""))[0] for a in build.asns[clique_nodes]],
        "peering policy": [AS_NAMES.get(int(a), ("", ""))[1] for a in build.asns[clique_nodes]],
        "rank, peering both": pr_rank[clique_nodes],
        "rank, peering none": rank_none[clique_nodes],
    }
).sort_values("rank, peering none").reset_index(drop=True)
```

```python
node_2828 = int(index_of(build.asns, np.array([2828]))[0])
print(
    f"AS 2828: {n_customers[node_2828]} customers, {n_providers[node_2828]} providers, "
    f"{n_peers[node_2828]} peers; rank {pr_rank[node_2828]} with peering both, "
    f"{rank_none[node_2828]} with peering none"
)
```

Under `none` an AS receives rank along links only from its customers, and AS 2828 has 2.

<!-- cell -->

## 9. Extensions

Two short extensions, after the core answers above.

### 9.1 Customer cone as an external reference

CAIDA also ships, for the same snapshot, the *customer cone* of every AS: the ASes reachable from it by going down customer links. It is a size measure that CAIDA computes from the observed paths and the same inferred relationships. That makes it an external reference ranking, but not independent evidence. The code below reads the cone file and, as a check, recomputes cones directly from the relationships.

```inline
pagerank.caida:CustomerCones
pagerank.caida:read_ppdc_ases
pagerank.caida:customer_cone_sizes
```

```python
cones = read_ppdc_ases(PPDC)
cone_size = np.ones(graph.n)  # an AS with no cone line has no customers: size 1
position = np.clip(np.searchsorted(cones.asns, build.asns), 0, cones.asns.shape[0] - 1)
listed = cones.asns[position] == build.asns
cone_size[listed] = cones.cone_size[position[listed]]
print(f"ASes with a cone line: {int(listed.sum()):,} of {graph.n:,}")

cone_top1000 = ranking(cone_size)[:1000]


def versus_cone(scores: np.ndarray, name: str) -> dict:
    union = np.union1d(cone_top1000, ranking(scores)[:1000])
    return {
        "measure": name,
        "top-10 overlap": top_k_overlap(cone_size, scores, 10),
        "top-100 overlap": top_k_overlap(cone_size, scores, 100),
        "tau-b, top-1000 union": kendall_tau(cone_size, scores, subset=union),
    }


pd.DataFrame(
    [
        versus_cone(pr, "PageRank, peering both"),
        versus_cone(pr_none, "PageRank, peering none"),
        versus_cone(in_degree, "in-degree"),
    ]
).round(3)
```

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, scores, title in (
    (axes[0], pr, "peering both"),
    (axes[1], pr_none, "peering none"),
):
    ax.scatter(cone_size, scores, s=4, alpha=0.25)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("customer cone size")
    ax.set_title(f"PageRank, {title}")
    ax.grid(True, which="both", alpha=0.3)
axes[0].set_ylabel("PageRank")
fig.tight_layout()
plt.show()
```

The cone measures how many networks sit below an AS in the hierarchy. PageRank with peering removed agrees with it most. There the rank flows only up customer-provider links, which is the relation the cone counts. With peering included the agreement drops, which fits peering edges giving rank to ASes whose cone is small. In-degree agrees least.

```python
union_cone = np.union1d(cone_top1000, order_pr[:1000])
own_cone = customer_cone_sizes(snapshot, build.asns[union_cone].tolist())
print(f"recursive cone >= CAIDA cone for all {union_cone.size:,} ASes checked: {bool((own_cone >= cone_size[union_cone]).all())}")
```

The two cone definitions are not the same object. CAIDA's cone is the set seen through observed paths, and the recursive one follows every inferred customer link, so it can only be larger. The comparison above uses CAIDA's.

### 9.2 The damping factor

The damping factor $\alpha$ sets how far a surfer follows links before teleporting. For $\alpha = 0.5,\ 0.85,\ 0.99$ the table gives the iterations needed, the estimate $\lceil\ln(10^{-10})/\ln\alpha\rceil$, the observed rate (median ratio of successive residuals over the second half of the run), the share of the PageRank mass held by the closed class of section 5, and how much the ranking moves relative to $\alpha=0.85$.

```python
rows = []
for alpha in (0.50, 0.85, 0.99):
    run = pagerank_power(graph, alpha=alpha, tol=TOL, max_iter=5000)
    residuals = np.array(run.residuals)
    tail = residuals[residuals.size // 2 :]
    union_alpha = np.union1d(ranking(run.vector)[:1000], order_pr[:1000])
    rows.append(
        {
            "alpha": alpha,
            "iterations": run.iterations,
            "alpha^k estimate": int(np.ceil(np.log(TOL) / np.log(alpha))),
            "observed rate": float(np.median(tail[1:] / tail[:-1])),
            "mass in the closed class": float(run.vector[~structure.transient_mask].sum()),
            "top-10 overlap with 0.85": top_k_overlap(run.vector, pr, 10),
            "tau-b with 0.85 (top-1000 union)": kendall_tau(run.vector, pr, subset=union_alpha),
        }
    )
    assert rows[-1]["observed rate"] < alpha
pd.DataFrame(rows).round(3)
```

The measured counts are well below the estimate: the observed rate is below $\alpha$ because the second eigenvalue of the matrix is smaller than $\alpha$. The top of the ranking changes with $\alpha$: a smaller $\alpha$ puts more weight on teleportation and a larger one on the link structure.

<!-- cell -->

## 10. Limitations and conclusions

**Limitations.**

- The relationships are inferred from BGP paths, not observed. Some of them are wrong.
- The snapshot is one month. The graph changes, and a ranking for another month would differ in its details.
- Peering links are under-observed in BGP data, because they are only announced to the peer and its customers. So the graph under-counts them, and the true share of peering edges is probably above the 81% measured here.
- PageRank here measures position in the graph of agreements. It does not measure traffic, revenue or the reach of an AS in any physical sense.
- A single damping factor, 0.85, is used for the main results, from the web setting. Section 9.2 shows how far the ranking moves for other values.
- Peering is tested only as both directions or none. Weights between the two, and several snapshots over time, would be the next experiments.

**Conclusions.**

The data says who pays whom. Reading that payment as a vote for the provider is a choice, and so is what to do with peering. I tested the second one, and it moves the ranking a lot. With an edge each way no AS is dangling, and the networks that peer widely rise to the top. Without peering, 494 ASes are dangling, all 18 clique members among them, and only 5 of the top 20 stay in the top 20.

The dangling treatments agree on this graph. With uniform teleportation, replacing the dangling rows and normalising the solution at the end give the same vector; section 4 checks it on a fixture whose answer I derived by hand, and section 8 on the real graph. The number that changes is the mass on dangling ASes, 22.5% without peering and none with it, and that comes from the modelling decision.

A high PageRank means an AS is central in the graph of commercial agreements. The clique is near the top, with 14 of its 18 members in the top 100, but only 4 of them make the top 20. The rest of the top 20 are networks with thousands of peers and few customers. Hurricane Electric is first because it has both.

In-degree is where PageRank has to justify itself, and at the top it barely does. The two rankings share 9 of the top 10 and 44 of the top 50, so counting in-links already gives almost the same names. The order is another matter: tau-b is 0.735 on the top-1000 union, and the 0.977 over all ASes is raised by the 70% that have no in-link and tie in both rankings. The differences are the ones the method predicts. PageRank puts AS721 (US Department of Defense) 582nd on 3 in-links; in-degree puts it 12,867th. The ASes that in-degree prefers have around 140 in-links each, and each of those links delivers about twenty times less rank. Six of the ten get half or more of their in-links from ASes with more than a thousand out-links, which split their rank very thin. That is the vote dilution I had seen in the lecture on the four-page example, here on 80,000 ASes. The other four collect most of theirs from small customers that have little rank to pass on.

The extensions agree with this reading. CAIDA's customer cone agrees much better with the ranking without peering (tau-b 0.625) than with the main one (0.095), so with peering PageRank measures something the cone does not. The power method needs 25, 69 and 215 iterations at alpha 0.5, 0.85 and 0.99, fewer than the alpha^k estimate each time. The top of the ranking does move with alpha, though, and 0.85 is a convention I borrowed from the web.

My short version of the project: on the AS graph, PageRank is in-degree with weighted votes, and how peering is modelled matters more than the algorithm.

**What I learned.**

- I learned how to implement PageRank with sparse matrices so I could run it on more than 80,000 autonomous systems.
- I learned why nodes with no outgoing links need special treatment and how to redistribute their probability mass.
- My first test for the hand-calculated example passed without any assertions, so I added exact checks and made sure a deliberately wrong answer failed.
- I was surprised that removing peering links changed 15 of the top 20 networks and produced 494 dangling nodes.
- PageRank and in-degree shared nine of the top ten, but looking at individual votes showed me why a few concentrated votes can outweigh many diluted ones.
- I came away understanding how much a ranking depends on the network I choose to model and what I treat as a link.

## References

- The CAIDA AS Relationships Dataset, 2026-09-01, https://www.caida.org/catalog/datasets/as-relationships/
- M. Luckie, B. Huffaker, A. Dhamdhere, V. Giotsas, k. claffy. *AS Relationships, Customer Cones, and Validation.* IMC, 2013.
- L. Page, S. Brin, R. Motwani, T. Winograd. *The PageRank Citation Ranking: Bringing Order to the Web.* Stanford InfoLab, 1999.
- A. N. Langville, C. D. Meyer. *Google's PageRank and Beyond: The Science of Search Engine Rankings.* Princeton University Press, 2006.
- PeeringDB, https://www.peeringdb.com, and ARIN RDAP for AS 721, retrieved 2026-11-23.

```python
print(f"total run time of this notebook: {time.perf_counter() - T0:.0f} s")
```
