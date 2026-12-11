import os
# Zero-shot Gemini baseline on the 100 gold samples. Needs env var GEMINI_API_KEY.


# ======================================================================
# [original notebook cell index 187]
# ======================================================================
# CELL 3 FINAL: Baseline LLM dengan model terbaru

import json, time
from tqdm import tqdm
from sklearn.metrics import f1_score
import pandas as pd
from google import genai

API_KEY = os.environ['GEMINI_API_KEY']  # set as environment variable; never commit keys
client = genai.Client(api_key=API_KEY)

# Deteksi model yang tersedia
print("Mencari model yang tersedia...")
available = []
try:
    for m in client.models.list():
        name = m.name
        if 'flash' in name.lower() or 'pro' in name.lower():
            available.append(name)
except Exception as e:
    print(f"Tidak bisa list model: {e}")

print(f"Model ditemukan: {available[:10]}\n")

# Pilih model: prioritas 3.8-flash, fallback ke list
MODEL_NAME = None
for candidate in ['models/gemini-3.8-flash', 'gemini-3.8-flash',
                  'models/gemini-3.5-flash', 'gemini-3.5-flash',
                  'models/gemini-2.5-flash', 'gemini-2.5-flash']:
    if candidate in available or candidate.replace('models/', '') in [a.replace('models/', '') for a in available]:
        MODEL_NAME = candidate
        break

if MODEL_NAME is None and available:
    MODEL_NAME = available[0]
elif MODEL_NAME is None:
    MODEL_NAME = 'models/gemini-3.8-flash'

print(f"Menggunakan model: {MODEL_NAME}\n")

# Test API
print("Testing API...")
try:
    test = client.models.generate_content(
        model=MODEL_NAME, contents='Jawab "OK" saja.'
    )
    print(f"✅ API aktif. Respons: {test.text.strip()}\n")
except Exception as e:
    print(f"❌ Gagal dengan {MODEL_NAME}: {e}")
    print("\nCoba model lain...")
    for m in available:
        try:
            test = client.models.generate_content(model=m, contents='OK?')
            MODEL_NAME = m
            print(f"✅ Berhasil dengan model: {m}\n")
            break
        except:
            continue

# Label
EMO_LABELS = ['MARAH', 'SEDIH', 'TAKUT', 'SENANG', 'CINTA', 'TERKEJUT', 'NETRAL']
ASP_LABELS = ['PERFORMA_BATERAI', 'KEMUDAHAN_CHARGING', 'HARGA_SUBSIDI',
              'INFRASTRUKTUR', 'AFTERSALES']

PROMPT = """Anda anotator ahli bahasa Indonesia domain sepeda motor listrik.
Klasifikasi emosi dan aspek dari komentar TikTok/YouTube.

Emosi: MARAH, SEDIH, TAKUT, SENANG, CINTA, TERKEJUT, NETRAL
Aspek: PERFORMA_BATERAI, KEMUDAHAN_CHARGING, HARGA_SUBSIDI, INFRASTRUKTUR, AFTERSALES

Jawab HANYA dengan JSON satu baris:
{"emotion": "...", "aspect": "..."}"""

def parse(text):
    try:
        s = text.find('{'); e = text.rfind('}') + 1
        d = json.loads(text[s:e])
        emo = str(d.get('emotion', '')).upper().strip()
        asp = str(d.get('aspect', '')).upper().strip()
        return (emo if emo in EMO_LABELS else 'NETRAL',
                asp if asp in ASP_LABELS else 'INFRASTRUKTUR')
    except:
        emo = next((l for l in EMO_LABELS if l in text.upper()), 'NETRAL')
        asp = next((l for l in ASP_LABELS if l in text.upper()), 'INFRASTRUKTUR')
        return emo, asp

# Jalankan
results = []
print(f"Menjalankan {MODEL_NAME} (zero-shot)...\n")
for i, (_, row) in enumerate(tqdm(gold.iterrows(), total=len(gold))):
    prompt = PROMPT + f"\n\nKomentar: {row['text_clean']}\nJawaban:"
    emo, asp = 'NETRAL', 'INFRASTRUKTUR'
    for attempt in range(3):
        try:
            resp = client.models.generate_content(model=MODEL_NAME, contents=prompt)
            emo, asp = parse(resp.text)
            break
        except Exception as e:
            err = str(e)
            if '429' in err or 'RESOURCE_EXHAUSTED' in err:
                time.sleep(5)
            elif attempt == 2:
                print(f"\n⚠️ Sampel {i} gagal: {e}")
                time.sleep(2)
            else:
                time.sleep(2)
    results.append({'emotion_llm': emo, 'aspect_llm': asp})
    time.sleep(4.5)

# Simpan
df_llm = pd.DataFrame(results)
df_llm['emotion_gold'] = gold['emotion_gold'].values
df_llm['aspect_gold'] = gold['aspect_gold'].values
df_llm.to_csv('llm_zeroshot.csv', index=False)

f1_emo = f1_score(df_llm['emotion_gold'], df_llm['emotion_llm'], average='macro')
f1_asp = f1_score(df_llm['aspect_gold'], df_llm['aspect_llm'], average='macro')

print()
print("=" * 55)
print("HASIL BASELINE LLM (zero-shot)")
print("=" * 55)
print(f"F1 emosi: {f1_emo:.3f}")
print(f"F1 aspek: {f1_asp:.3f}")
print(f"\nBandingkan dengan ansembel Anda: 0.205 / 0.402")
print("=" * 55)

from google.colab import files
files.download('llm_zeroshot.csv')
print("\n✅ File llm_zeroshot.csv ter-download.")
