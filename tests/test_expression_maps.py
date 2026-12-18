"""Small synthetic checks. No study data or network required."""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from build_asd_inputs import strict_bins, DROP
from expression_maps import matched_tables


class TestSteps(unittest.TestCase):
    def test_bins(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/"bins.tsv"
            pd.DataFrame(dict(gene=["A","A","B","B","Z"], gene_id=["id1","id1","id2","id3","id4"],
                oe_lof_upper_bin=[2,0,3,4,1], canonical=[True,False,True,True,True])).to_csv(f,sep="\t",index=False)
            gtex = Path(tmp)/"matrix.gct"
            rows = pd.DataFrame(dict(Name=["id1.1","id2.1","id3.2","id4.3"], Description=["A","B","B","NEW"]))
            for col in sorted(DROP)+[f"T{i}" for i in range(39)]:
                rows[col]=1.0
            rows.to_csv(gtex,sep="\t",index=False)
            maps,audit,_ = matched_tables(gtex,f)
            self.assertEqual(maps["strict"][0].to_dict(), {"A":0})
            self.assertEqual(maps["canonical"][0].to_dict(), {"A":20,"Z":10})
            self.assertEqual(audit["canonical"]["ambiguous_symbols"],["B"])
            self.assertEqual(strict_bins(f,False).set_index("gene").decile["A"],0)

if __name__ == "__main__":
    unittest.main()
