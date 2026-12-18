"""Match gnomAD to GTEx by symbol or Ensembl gene ID."""
import pandas as pd


def matched_tables(gtex, constraint, diagnostic=False):
    from build_asd_inputs import DROP
    with gtex.open() as src:
        skip = 2 if src.readline().startswith("#") else 0
    raw = pd.read_csv(gtex, sep="\t", skiprows=skip)
    tissues = [c for c in raw if c not in DROP | {"Name", "Description"}]
    if len(tissues) != 39 or not DROP.issubset(raw.columns):
        raise ValueError("Expected the GTEx v8 median matrix with 39 retained tissues")
    if raw[tissues].isna().any().any() or raw[tissues].min().min() < 0:
        raise ValueError("Missing or negative TPM")
    cols = ["gene", "oe_lof_upper_bin"] + ([] if diagnostic else ["canonical", "gene_id"])
    source = pd.read_csv(constraint, sep="," if diagnostic else "\t", usecols=cols, low_memory=False)
    source["decile"] = pd.to_numeric(source.oe_lof_upper_bin, errors="raise") * 10
    valid = source.dropna(subset=["gene", "decile"]).copy()
    if valid.empty or not valid.decile.isin(range(0,100,10)).all():
        raise ValueError("Expected valid bins 0 to 9")
    valid["decile"] = valid.decile.astype(int)
    strict = valid.groupby("gene", as_index=False).decile.min()
    joins = {"strict": strict.merge(raw, left_on="gene", right_on="Description", validate="1:m")}
    if not diagnostic:
        canon = valid[valid.canonical.astype(str).str.lower().isin(["true","1","1.0","yes"])].copy()
        if canon.empty:
            raise ValueError("No canonical transcript records")
        canon["gene_id"] = canon.gene_id.str.split(".",regex=False).str[0]
        raw["gene_id"] = raw.Name.str.split(".",regex=False).str[0]
        joins["canonical"] = canon.dropna(subset=["gene_id"]).merge(raw.dropna(subset=["gene_id"]), on="gene_id")
    maps, audit = {}, {}
    for name, pairs in joins.items():
        repeated = pairs.gene.duplicated(keep=False)
        selected = pairs.loc[~repeated].set_index("gene").sort_index()
        maps[name] = (selected.decile, selected[tissues])
        audit[name] = dict(joined_rows=len(pairs), ambiguous_symbols=sorted(pairs.loc[repeated,"gene"].unique()),
                           unique_symbols=len(selected), renamed_symbols=int((selected.Description!=selected.index).sum()))
    return maps, audit, len(source)-len(valid)
