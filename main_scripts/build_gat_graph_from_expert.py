# -*- coding: utf-8 -*-
"""
Build graph structure (adjacency) from expert knowledge + data, and visualize it.
- Expert knowledge: --edges or --edge_file (auto-detect work_dirs/graph/edges.txt if missing)
- Data-driven: Pearson/Spearman/LagCorr from time series in Excel/CSV
- Fusion: max/sum/alpha
- Optional: drop zero-variance features (default on)
- Visualization: NetworkX + Matplotlib (expert edges in red)
"""

import os
import argparse
from typing import List, Tuple, Set, Optional

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def normalize(A: np.ndarray) -> np.ndarray:
    A = np.array(A, dtype=float)
    m = A.max() if A.size else 0.0
    return A / (m + 1e-12) if m > 0 else A



def count_edges(A: np.ndarray, undirected: bool) -> int:
    M = (np.array(A) > 0).astype(int)
    np.fill_diagonal(M, 0)
    if undirected:
        return int(np.triu(M, k=1).sum())
    else:
        return int(M.sum())

def _read_excel(sheet_path: str, header):
    df = pd.read_excel(sheet_path, header=header, sheet_name=None)
    if isinstance(df, dict):
        # take the first sheet
        df = next(iter(df.values()))
    return df


def read_nodes_from_header(file_path: str, header_row_idx: int = 2, sheet_name: Optional[str] = None) -> List[str]:
    """
    Read node names. Prefer row `header_row_idx` (1-based); if file has fewer rows,
    fall back to using the first row as header.
    """
    ext = os.path.splitext(file_path)[1].lower()
    row0 = header_row_idx - 1

    if ext in ['.xlsx', '.xls']:
        df = pd.read_excel(file_path, header=None, sheet_name=sheet_name) if sheet_name else _read_excel(file_path, header=None)
        if isinstance(df, dict):
            df = next(iter(df.values()))
    else:
        df = pd.read_csv(file_path, header=None, encoding='utf-8', engine='python')

    if row0 < len(df):
        names = df.iloc[row0, :].astype(str).tolist()
    else:
        print(f"[INFO] header_row_idx={header_row_idx} exceeds total rows ({len(df)}); fallback to first-row header")
        if ext in ['.xlsx', '.xls']:
            df2 = pd.read_excel(file_path, header=0, sheet_name=sheet_name) if sheet_name else _read_excel(file_path, header=0)
            if isinstance(df2, dict):
                df2 = next(iter(df2.values()))
        else:
            df2 = pd.read_csv(file_path, header=0, encoding='utf-8', engine='python')
        names = [str(c) for c in df2.columns.tolist()]

    seen: Set[str] = set()
    nodes: List[str] = []
    for n in names:
        n2 = str(n).strip()
        if n2 and n2 not in seen:
            nodes.append(n2)
            seen.add(n2)
    return nodes


def load_timeseries(file_path: str, header_row_idx: int = 2, data_start_row: Optional[int] = None,
                    sheet_name: Optional[str] = None) -> pd.DataFrame:
    """
    Load time series as DataFrame (rows=time, columns=variables).
    Preferred: read full with header=None, take row `header_row_idx` as columns,
    and data from next row; if not enough rows, fallback to header=0 and use below rows.
    """
    ext = os.path.splitext(file_path)[1].lower()

    if data_start_row is None:
        data_start_row = header_row_idx + 1
    header0 = header_row_idx - 1
    data0 = data_start_row - 1

    # read without header
    if ext in ['.xlsx', '.xls']:
        df_all = pd.read_excel(file_path, header=None, sheet_name=sheet_name) if sheet_name else _read_excel(file_path, header=None)
        if isinstance(df_all, dict):
            df_all = next(iter(df_all.values()))
    else:
        df_all = pd.read_csv(file_path, header=None, encoding='utf-8', engine='python')

    if header0 < len(df_all):
        cols = df_all.iloc[header0, :].astype(str).tolist()
        data_df = df_all.iloc[data0:, :].copy()
        data_df.columns = cols
    else:
        print(f"[INFO] header_row_idx={header_row_idx} exceeds total rows ({len(df_all)}); fallback to first-row header")
        if ext in ['.xlsx', '.xls']:
            df2 = pd.read_excel(file_path, header=0, sheet_name=sheet_name) if sheet_name else _read_excel(file_path, header=0)
            if isinstance(df2, dict):
                df2 = next(iter(df2.values()))
        else:
            df2 = pd.read_csv(file_path, header=0, encoding='utf-8', engine='python')
        data_df = df2.copy()

    # numeric coercion and cleaning
    for c in list(data_df.columns):
        data_df[c] = pd.to_numeric(data_df[c], errors='coerce')
    data_df = data_df.dropna(axis=1, how='all').dropna(axis=0, how='all')
    data_df = data_df.ffill().bfill()
    return data_df


def _clean_edge_token(s: str) -> str:
    return s.strip().replace('，', ',').replace('；', ';').replace('\t', ' ')


def parse_edges_from_string(edge_str: str) -> List[Tuple[str, str]]:
    if not edge_str:
        return []
    s = _clean_edge_token(edge_str.replace('\n', ';'))
    pairs: List[Tuple[str, str]] = []
    for seg in [x.strip() for x in s.split(';') if x.strip()]:
        seg = _clean_edge_token(seg)
        if ',' in seg:
            u, v = [t.strip() for t in seg.split(',', 1)]
        else:
            parts = [p for p in seg.split() if p.strip()]
            if len(parts) < 2:
                continue
            u, v = parts[0], parts[1]
        if u and v:
            pairs.append((u, v))
    return pairs


def parse_edges_from_file(edge_file: str) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    with open(edge_file, 'r', encoding='utf-8') as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith('#'):
                continue
            s = _clean_edge_token(s)
            if ',' in s:
                u, v = [x.strip() for x in s.split(',', 1)]
            else:
                parts = [p for p in s.split() if p.strip()]
                if len(parts) < 2:
                    continue
                u, v = parts[0], parts[1]
            if u and v:
                pairs.append((u, v))
    return pairs



def normalize_name(s: str) -> str:
    return str(s).strip().upper().replace(' ', '')


def build_prior_adjacency(nodes: List[str], edges: List[Tuple[str, str]], undirected: bool) -> np.ndarray:
    idx = {n: i for i, n in enumerate(nodes)}
    # 允许用“去空格+大写”的规范名进行匹配，避免专家边与数据列名细微差异
    for i, n in enumerate(nodes):
        idx.setdefault(normalize_name(n), i)
    N = len(nodes)
    A = np.zeros((N, N), dtype=float)
    for (u, v) in edges:
        uu, vv = normalize_name(u), normalize_name(v)
        iu, iv = idx.get(uu), idx.get(vv)
        if iu is None or iv is None:
            print(f'[WARN] Expert edge contains unknown node, ignored: {u}, {v}')
            continue
        A[iu, iv] = 1.0
        if undirected:
            A[iv, iu] = 1.0
    np.fill_diagonal(A, 0.0)
    return A


def association_matrix_from_data(nodes: List[str], data_df: pd.DataFrame,
                                 method: str = 'pearson',
                                 undirected: bool = False,
                                 lag_max: int = 5) -> np.ndarray:
    cols = [c for c in nodes if c in data_df.columns]
    if len(cols) < 2:
        raise ValueError('Not enough numeric columns to compute associations')
    X = data_df[cols]
    N = len(cols)
    name_to_pos = {n: i for i, n in enumerate(cols)}
    A = np.zeros((N, N), dtype=float)

    if method in ('pearson', 'spearman'):
        corr = X.corr(method=method).values
        W = np.abs(corr)
        np.fill_diagonal(W, 0.0)
        A = W
    elif method == 'lagcorr':
        arr = X.values.astype(float)
        for i in range(N):
            xi = arr[:, i]
            for j in range(N):
                if i == j:
                    continue
                xj = arr[:, j]
                best = 0.0
                best_dir = 0
                for lag in range(-lag_max, lag_max + 1):
                    if lag == 0:
                        v = np.corrcoef(xi, xj)[0, 1]
                        val = abs(v) if np.isfinite(v) else 0.0
                        if val > best:
                            best = val
                            best_dir = 0
                    elif lag > 0:
                        s1 = xi[:-lag]
                        s2 = xj[lag:]
                        v = np.corrcoef(s1, s2)[0, 1] if len(s1) > 2 else np.nan
                        val = abs(v) if np.isfinite(v) else 0.0
                        if val > best:
                            best = val
                            best_dir = +1
                    else:
                        L = -lag
                        s1 = xj[:-L]
                        s2 = xi[L:]
                        v = np.corrcoef(s1, s2)[0, 1] if len(s1) > 2 else np.nan
                        val = abs(v) if np.isfinite(v) else 0.0
                        if val > best:
                            best = val
                            best_dir = -1
                if best_dir >= 0:
                    A[i, j] = best
                if best_dir <= 0:
                    A[j, i] = max(A[j, i], best) if best_dir < 0 else max(A[j, i], best)
        np.fill_diagonal(A, 0.0)
        if undirected:
            A = np.maximum(A, A.T)
    else:
        raise ValueError(f'Unknown method: {method}')

    fullA = np.zeros((len(nodes), len(nodes)), dtype=float)
    for i, ni in enumerate(nodes):
        if ni not in name_to_pos:
            continue
        si = name_to_pos[ni]
        for j, nj in enumerate(nodes):
            if nj not in name_to_pos:
                continue
            sj = name_to_pos[nj]
            fullA[i, j] = A[si, sj]
    np.fill_diagonal(fullA, 0.0)
    return fullA


def combine_matrices(A_prior: np.ndarray, A_data: np.ndarray,
                     strategy: str = 'max', alpha: float = 0.5) -> np.ndarray:
    Ap = normalize(A_prior)
    Ad = normalize(A_data)
    if strategy == 'max':
        C = np.maximum(Ap, Ad)
    elif strategy == 'sum':
        C = Ap + Ad
        C = normalize(C)
    elif strategy == 'alpha':
        C = alpha * Ap + (1 - alpha) * Ad
    else:
        raise ValueError(f'Unknown combine strategy: {strategy}')
    np.fill_diagonal(C, 0.0)
    return C


def sparsify(A: np.ndarray, threshold: Optional[float], top_k: Optional[int], undirected: bool) -> np.ndarray:
    B = A.copy()
    if threshold is not None:
        B[B < float(threshold)] = 0.0
    if top_k is not None and top_k > 0:
        if undirected:
            tri = np.triu(B, k=1)
            flat = tri.flatten()
            if (flat > 0).any():
                k_eff = min(top_k, int((flat > 0).sum()))
                if k_eff > 0:
                    kth = np.partition(flat, -k_eff)[-k_eff]
                else:
                    kth = 0.0
            else:
                kth = 0.0
            tri[tri < kth] = 0.0
            B = tri + tri.T
        else:
            for i in range(B.shape[0]):
                row = B[i, :]
                pos = np.where(row > 0)[0]
                if len(pos) > top_k:
                    idx = pos[np.argsort(row[pos])[:-top_k]]
                    row[idx] = 0.0
                B[i, :] = row
    np.fill_diagonal(B, 0.0)
    return B


def visualize_graph(A: np.ndarray, nodes: List[str], out_png: str,
                    undirected: bool, expert_mask: Optional[np.ndarray] = None):
    G = nx.Graph() if undirected else nx.DiGraph()
    N = len(nodes)
    for i in range(N):
        G.add_node(i, label=nodes[i])
    edges = []
    colors = []
    widths = []
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            w = A[i, j]
            if w <= 0:
                continue
            edges.append((i, j, w))
            is_expert = False
            if expert_mask is not None and expert_mask.shape == A.shape:
                is_expert = expert_mask[i, j] > 0
            colors.append('#e74c3c' if is_expert else '#7f8c8d')
            widths.append(1.0 + 4.0 * float(w))
    G.add_weighted_edges_from(edges)

    pos = nx.spring_layout(G, seed=42, k=None)
    plt.figure(figsize=(10, 8), dpi=150)
    nx.draw_networkx_nodes(G, pos, node_size=500, node_color='#3498db')
    nx.draw_networkx_labels(G, pos, labels={i: nodes[i] for i in range(N)}, font_size=8, font_color='white')
    if edges:
        (nx.draw_networkx_edges(G, pos, edgelist=[(u, v) for (u, v, _) in edges], edge_color=colors, width=widths, arrows=True, arrowstyle='-|>', arrowsize=12, connectionstyle='arc3,rad=0.08') if not undirected else nx.draw_networkx_edges(G, pos, edgelist=[(u, v) for (u, v, _) in edges], edge_color=colors, width=widths))
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches='tight')
    plt.close()


def save_csv(A: np.ndarray, nodes: List[str], path: str):
    df = pd.DataFrame(A, index=nodes, columns=nodes)
    df.to_csv(path, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Build graph with expert knowledge + data, and visualize')
    parser.add_argument('--file_path', type=str, default='data/swat/SWaT_dataset.xlsx', help='Data file (Excel/CSV)')
    parser.add_argument('--sheet_name', type=str, default=None, help='Excel sheet name (optional)')
    parser.add_argument('--header_row_idx', type=int, default=2, help='Header row (1-based). Falls back to first row if out-of-range')
    parser.add_argument('--data_start_row', type=int, default=None, help='Data start row (1-based). Defaults to header+1. Ignored in fallback mode')

    parser.add_argument('--edges', type=str, default='', help='Expert edges string, e.g. "A,B; C,D"')
    parser.add_argument('--edge_file', type=str, default='', help='Expert edge file, each line as "u,v" or "u v"')

    parser.add_argument('--undirected', action='store_true', default=True, help='Build undirected graph (default undirected)')
    parser.add_argument('--directed', action='store_true', default=False, help='Force directed graph')

    parser.add_argument('--method', type=str, default='pearson', choices=['pearson', 'spearman', 'lagcorr'],
                        help='Data-driven association method')
    parser.add_argument('--lag_max', type=int, default=5, help='Max lag for lagcorr')

    parser.add_argument('--combine', type=str, default='max', choices=['max', 'sum', 'alpha'],
                        help='Fusion strategy of prior and data')
    parser.add_argument('--alpha', type=float, default=0.5, help='Alpha weight for combine=alpha')

    parser.add_argument('--threshold', type=float, default=0.4, help='Edge threshold; values below are zeroed')
    parser.add_argument('--top_k', type=int, default=None, help='Sparsify: keep top-k edges per node (undirected: global top-k)')

    parser.add_argument('--out_dir', type=str, default='work_dirs/graph', help='Output directory')
    parser.add_argument('--remove_zero_var', action='store_true', default=True, help='Drop zero-variance features (default on)')
    parser.add_argument('--var_scope', type=str, choices=['all','train'], default='train',
                        help='零方差统计的作用域：all=全数据；train=仅训练窗口')
    parser.add_argument('--train_row_start', type=int, default=4, help='训练窗口起始行（Excel 绝对行，1-based）')
    parser.add_argument('--train_row_end', type=int, default=5000, help='训练窗口终止行（Excel 绝对行，1-based，开区间）')
    parser.add_argument('--align_zero_var_file', type=str, default='work_dirs/zero_var_dropped.txt',
                        help='与训练阶段一致的零方差列清单（Dataset写入的路径），若存在将据此对齐节点')
    parser.add_argument('--export_neo4j', action='store_true', default=False, help='Export nodes/edges CSV and Cypher for Neo4j import')
    parser.add_argument('--neo4j_label', type=str, default='Node', help='Neo4j node label')
    parser.add_argument('--neo4j_rel_type', type=str, default='RELATES', help='Neo4j relationship type')
    args = parser.parse_args()
    if args.directed:
        args.undirected = False
    print(f'[INFO] Method={args.method}, Undirected={args.undirected}, Combine={args.combine}, Alpha={args.alpha}')

    ensure_dir(args.out_dir)

    # 1) Load data (with robust header fallback)
    data_df = load_timeseries(args.file_path, args.header_row_idx, args.data_start_row, args.sheet_name)

    # 2) Drop zero-variance columns（可按训练窗口）
    if args.remove_zero_var:
        df_for_var = data_df
        if args.var_scope == 'train' and args.train_row_start is not None and args.train_row_end is not None:
            # 将 Excel 绝对行号转换为 data_df 索引
            dsr = args.data_start_row if args.data_start_row is not None else (args.header_row_idx + 1)
            data0 = dsr - 1  # 0-based 起始
            s = max(0, int(args.train_row_start) - 1 - data0)
            e = max(s, min(len(data_df), int(args.train_row_end) - 1 - data0))
            df_for_var = data_df.iloc[s:e, :]
            print(f"[INFO] Zero-variance scope=train, slice data_df[{s}:{e}] for variance calc")
        var = df_for_var.var(numeric_only=True)
        keep_cols = [c for c in data_df.columns if c in var.index and float(var.get(c, 0.0)) > 0.0]
        drop_cols = [c for c in data_df.columns if c not in keep_cols]
        if len(drop_cols) > 0:
            with open(os.path.join(args.out_dir, 'zero_var_dropped.txt'), 'w', encoding='utf-8') as f:
                for c in drop_cols:
                    f.write(str(c) + '\n')
            data_df = data_df[keep_cols]

    # 3) 节点集合严格等于“数据过滤后的列”以保证维度一致
    nodes = list(data_df.columns)
    print(f'[INFO] Nodes (after filtering, exact data columns): {len(nodes)}')

    # 4) Expert edges (auto-detect file if not provided)
    expert_pairs: List[Tuple[str, str]] = []
    candidate_edges = [
        args.edge_file if args.edge_file else '',
        os.path.join(args.out_dir, 'edges.txt'),
        os.path.join('work_dirs', 'graph', 'edges.txt'),
        os.path.join(os.path.dirname(__file__), 'graph', 'edge.txt'),
        os.path.join(os.path.dirname(__file__), 'graph', 'edges.txt')
    ]
    used_edge_file = ''
    for p in candidate_edges:
        if p and os.path.isfile(p):
            used_edge_file = p
            break
    if args.edges:
        expert_pairs += parse_edges_from_string(args.edges)
    if used_edge_file:
        expert_pairs += parse_edges_from_file(used_edge_file)
        print(f'[INFO] Using expert edges file: {used_edge_file}')
    else:
        if args.edge_file:
            print(f'[WARN] Expert edges file not found: {args.edge_file}')
        else:
            print('[INFO] No expert edge file; using data-only or --edges if provided')

    A_prior = build_prior_adjacency(nodes, expert_pairs, args.undirected)
    save_csv(A_prior, nodes, os.path.join(args.out_dir, 'A_prior.csv'))
    print(f'[INFO] Prior edges: {count_edges(A_prior, args.undirected)}')

    # 5) Data-driven association
    A_data = association_matrix_from_data(nodes, data_df, method=args.method,
                                          undirected=args.undirected, lag_max=args.lag_max)
    A_data = normalize(A_data)
    save_csv(A_data, nodes, os.path.join(args.out_dir, 'A_data.csv'))
    print(f'[INFO] Data edges: {count_edges(A_data, args.undirected)}')

    # 6) Fusion
    A_comb = combine_matrices(A_prior, A_data, strategy=args.combine, alpha=args.alpha)
    print(f'[INFO] Combined edges (pre-sparsify): {count_edges(A_comb, args.undirected)}')

    # 7) Sparsify and save
    A_out = sparsify(A_comb, threshold=args.threshold, top_k=args.top_k, undirected=args.undirected)
    save_csv(A_out, nodes, os.path.join(args.out_dir, 'A_combined.csv'))
    print(f'[INFO] Final edges: {count_edges(A_out, args.undirected)}')
    pd.DataFrame({'node': nodes, 'index': list(range(len(nodes)))}).to_csv(
        os.path.join(args.out_dir, 'nodes.csv'), index=False, encoding='utf-8')

    # 8) Visualize (expert edges in red)
    expert_mask = (A_prior > 0).astype(float)
    out_png = os.path.join(args.out_dir, 'graph.png')
    visualize_graph(A_out, nodes, out_png, undirected=args.undirected, expert_mask=expert_mask)
    print(f'[OK] Saved: {out_png}')
    print(f'[OK] Matrices saved to: {args.out_dir}')
    if args.export_neo4j:
        try:
            export_neo4j_csv(args.out_dir, nodes, A_out, (A_prior > 0).astype(float), args.undirected, args.neo4j_label, args.neo4j_rel_type)
            print(f'[OK] Neo4j CSV and Cypher saved to: {args.out_dir}')
        except Exception as e:
            print(f'[WARN] Neo4j export failed: {e}')


if __name__ == '__main__':
    main()






