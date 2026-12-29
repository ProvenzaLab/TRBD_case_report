"""Refit saved extracted FAUs and verify the retained-visit PCA/cluster results."""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('upstream_fau_analysis',HERE/'upstream_fau/madrs_cluster_proportion_scatter.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)
provenance=json.loads((HERE/'data/behavior/provenance.json').read_text())
frames=a.load_frame_level_aus_with_date_madrs(str(HERE/'upstream_fau/FAUs'))
frames=frames[frames.date.isin(provenance['retained_dates'])].copy()
assert len(frames)==provenance['n_frames']
clustered,pca,model,_=a.fit_global_pca_and_cluster(frames,2,3,'kmeans',a.DBSCAN_MIN_SAMPLES,None)
np.testing.assert_allclose(pca.explained_variance_ratio_,provenance['pca_explained_variance_ratio'],rtol=1e-12,atol=1e-12)
actual=a.aggregate_date_cluster_proportions(clustered,k_clusters=3)
expected=pd.read_csv(HERE/'data/behavior/reference_date_cluster_proportions.csv',dtype={'date':str,'unit_id':str})
# Match columns and retained-visit ordering explicitly.
actual=actual.sort_values('date').reset_index(drop=True)
expected=expected.sort_values('date').reset_index(drop=True)
pd.testing.assert_frame_equal(actual[expected.columns],expected,check_dtype=False,check_column_type=False,check_exact=False,rtol=1e-12,atol=1e-12)
out=HERE/'refit_results';out.mkdir(exist_ok=True)
actual.to_csv(out/'date_cluster_proportions.csv',index=False)
clustered.to_parquet(out/'frame_clusters.parquet',index=False)
(out/'validation.json').write_text(json.dumps({'passed':True,'n_frames':len(frames),'n_visits':len(actual),'pca_explained_variance_ratio':pca.explained_variance_ratio_.tolist(),'seed':42,'kmeans_n_init':50},indent=2)+'\n')
print('Refit PCA variance and cluster proportions match the saved reference to 1e-12.')
