"""PRIVATE -> PUBLIC conversion. Reads the private files (with comment text, timestamps) and writes text-free files to ../data.
Usage: PRIVATE_DIR=/path/to/private python build_public_data.py
Removed: raw/clean comment text, timestamps and row numbers. Added: text_id (first 12 hex of sha1(text_clean)) as join key and n_words."""
import os, glob, hashlib, pandas as pd
P=os.environ['PRIVATE_DIR']; O=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data'); os.makedirs(O,exist_ok=True)
tid=lambda s: hashlib.sha1(s.encode('utf8')).hexdigest()[:12]
g=pd.read_csv(glob.glob(os.path.join(P,'*gold_consensus*.csv'))[0]); g['text_id']=g.text_clean.map(tid); g['n_words']=g.text_clean.str.split().str.len()
# Individual annotator labels are NOT released (annotator consent not given): drop them with the text.
g.drop(columns=['text_clean','emotion_expert_p1','aspect_expert_p1','emotion_expert_p2','aspect_expert_p2','emotion_adjudicated','aspect_adjudicated','resolved_at_round'],errors='ignore').to_csv(os.path.join(O,'gold_labels.csv'),index=False)
for s in (42,13,27,55):
    f=[x for x in glob.glob(os.path.join(P,'*data_with_confidence_seed*.csv')) if f'seed{s}' in x][0]; d=pd.read_csv(f)
    d['text_id']=d.text_clean.map(tid); d['n_words']=d.text_clean.str.split().str.len(); assert d.text_id.is_unique
    d.drop(columns=['No','Tanggal/Waktu','text','Nomor','Tanggal/waktu','text_clean']).to_csv(os.path.join(O,f'predictions_seed{s}.csv'),index=False)
print('written to',os.path.abspath(O))
