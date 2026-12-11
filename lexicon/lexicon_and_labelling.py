# Lexicon (LEXICON_EV, ASPECT_LEXICON) and the priority patch, extracted verbatim from the notebook.
# Weak labels = first match in priority order. See notebook cells 8-13 for the labelling run.


# ======================================================================
# [original notebook cell index 8]
# ======================================================================
# CELL 04 — Lexicon (LEXICON_EV + ASPECT_LEXICON)
LEXICON_EV = {
    'MARAH': [
        'mahal','rugi','jelek','rusak','parah','kapok','bohong','zonk',
        'bobrok','lemot','nyesel','payah','gagal','kesel','jengkel',
        'marah','geram','emosi','ngamuk','bete','sebel','sebal','muak',
        'benci','tidak suka','bikin kesel','bikin emosi',
        'kecewa','menyesal','buang uang','tidak layak',
        'tipu','palsu','kacau','buruk','kualitas jelek','tidak sesuai',
        'mengecewakan','parah banget','tidak bisa','tidak jelas',
        'mending jangan','jangan beli','tidak rekomendasi','error','panas',
        'overheat','bermasalah','repet','susah','ribet','boros',
        'tidak puas','mending bensin','kapok beli',
        'buang-buang uang','rugi banget','jelek banget',
        'buruk banget','tidak berguna','sampah',
        'bikin kesal','bikin sakit hati','nyesel beli','tidak layak',
        'tidak sesuai ekspektasi','tidak profesional','tidak bertanggung jawab',
        'tipu-tipu','bohong banget','penipuan','scam','tidak bisa dipercaya',
        'parah sih','jelek sih','rugi sih','kapok sih','nyesel sih',
        'overprice','kemahalan','terlalu mahal','tidak masuk akal',
        'komplain','keluhan','protes','tidak puas banget',
    ],
    'SEDIH': [
        'sedih','kecewa','kasihan','merana','prihatin','kasian',
        'capek','lelah','letih','penat','pusing','bosen','bosan',
        'jenuh','males','malas','tidak semangat','hilang mood',
        'down','galau','murung','lesu','lemas','hampa',
        'tidak sesuai','beda','harapan','ekspektasi',
        'belum tercapai','belum kesampaian','sayang','sayangnya',
        'padahal','coba','kalau saja','seandainya','andai','menyesal',
        'pilu','hati hancur','patah hati','baper','nelangsa','miris',
        'nangis','mewek','menangis','sedu','hati','hatiku','perasaan',
        'sedih banget','duh','aduh','ya ampun','ya tuhan','sayang sekali',
        'disayangkan','menyedihkan','memprihatinkan','memilukan',
        'mengharukan','terharu','baper banget','gundah','gelisah',
        'nyesel','nyesel banget','menyesal banget',
        'kecewa banget','kecewa berat','sayang banget',
        'padahal mah','padahal bisa','padahal harusnya',
        'ekspektasi tinggi','harapan tinggi','belum sesuai harapan',
        'capek banget','lelah banget','letih banget',
        'galau banget','murung banget','hampa banget',
        'tidak berdaya','putus asa','menyerah',
        'tidak sanggup','berat banget','susah banget',
    ],
    'TAKUT': [
        'takut','meledak','kebakaran','khawatir','bahaya','kesetrum',
        'nyetrum','konslet','mogok','was-was','kuatir','cemas','gelisah',
        'resah','tidak tenang','overthinking','pikiran',
        'panik','ngeri','serem','horor','tidak yakin',
        'ragu','bimbang','riskan','berisiko','rawan','rawan bahaya',
        'tidak aman','tidak berani','belum berani','hati-hati',
        'waspada','baterai drop','baterai habis','kehabisan','kejauhan',
        'tidak nyaman','tidak sampai','stuck','mati','ngadat','rewel',
        'takut mati','takut hujan','takut banjir',
        'takut kejauhan','range anxiety','takut kehabisan','terbakar',
        'korslet','arus pendek','overcharge','kualitas baterai',
        'baterai rusak','baterai bocor',
        'takut kehabisan baterai','takut baterai habis','takut drop',
        'takut mogok','takut mati di jalan','takut stuck',
        'takut tidak sampai','takut jarak tempuh','takut jarak pendek','takut boros',
        'takut rusak','takut error','takut bermasalah',
        'takut cepat rusak','takut gampang rusak','takut rusak cepat',
        'takut mesin rusak','takut baterai rusak','takut motor rusak',
        'takut kecelakaan','takut jatuh','takut tabrakan',
        'takut nabrak','takut keserempet','takut terserempet',
        'bahaya banget','bahaya nih','bahaya banget sih',
        'tidak aman dipakai','riskan dipakai',
        'rawan kecelakaan','rawan rusak','rawan mogok','rawan mati',
        'rawan kebakaran','rawan konslet','rawan korslet',
        'ragu beli','belum yakin','belum yakin beli','tidak yakin beli',
        'ragu-ragu','masih ragu','masih bimbang',
        'perlu waspada','waspada banget','ekstra hati-hati',
        'perlu hati-hati','harus hati-hati',
        'khawatir banget','cemas banget','kepikiran terus',
        'takut rugi','takut nyesel','takut salah beli',
        'takut menyesal','takut kecewa','takut tidak sesuai',
        'belum berani beli','tidak berani beli','belum berani coba',
        'tidak berani coba','belum berani pakai','tidak berani pakai',
    ],
    'SENANG': [
        'hemat','keren','mantap','canggih','bagus','murah','subsidi',
        'mantul','irit','jos','worth it','puas','enak','nyaman',
        'luar biasa','hebat','top','sip','oke','bagus banget',
        'memuaskan','senang','bahagia','gembira','suka','cocok',
        'pas','sesuai','berkualitas','recommended','rekomendasi',
        'nilai plus','untung','hemat biaya','layak','terjangkau',
        'ramah','ramah lingkungan','praktis','mudah','gampang',
        'simple','efisien','keren banget','mantap jiwa','top banget',
        'puas banget','enak banget','nyaman banget','worth banget',
        'oke banget','sip banget','joss','joss gandos',
        'memuaskan banget','hebat banget','luar biasa banget',
        'recommended banget','rekomendasi banget','cocok banget',
        'sesuai banget','berkualitas banget','top markotop',
        'sangat memuaskan','sangat puas','sangat senang',
        'sangat merekomendasikan','highly recommended',
        'puas hati','puas sekali','senang sekali','bahagia sekali',
        'nilai lebih','value for money','harga sebanding',
        'harga sesuai','harga pas','murah meriah','hemat banget',
        'irit banget','irit sekali','irit parah',
        'mantap betul','mantap parah','keren parah','bagus parah',
        'tidak menyesal','tidak nyesel',
        'betul-betul bagus','benar-benar bagus','sungguh bagus',
    ],
    'CINTA': [
        'suka banget','cinta','bangga','idaman','love','favorit',
        'keren','kece','cakep','good looking','estetik','aesthetic',
        'cantik','ganteng','mengagumkan','memukau','menawan',
        'kece banget','cakep banget','estetik banget','suka','sukaa',
        'sukaaa','luv','iiy','favoritku','kesukaan','kesayangan',
        'sayang','cintaku','cintaa','gemar','sukai','pengen',
        'mimpi','impian','dambaan','tercinta','jatuh cinta','cinta mati',
        'pengen banget','bangga','membanggakan','prestasi','pencapaian',
        'produk lokal','buatan indonesia','made in indonesia',
        'kebanggaan','wujud cinta','karya anak bangsa','pengen punya',
        'pengen beli','wajib punya','must have',
        'bangga produk lokal','bangga buatan indonesia',
        'bangga made in indonesia','bangga produk indonesia',
        'cinta produk lokal','cinta lokal','cinta indonesia',
        'produk lokal bangga','produk indonesia bangga',
        'kebanggaan bangsa','kebanggaan indonesia',
        'karya indonesia','buatan anak bangsa',
        'made in id','produk dalam negeri',
        'kece parah','kece abis','kece badai',
        'cakep parah','cakep abis',
        'mengagumkan banget','memukau banget','menawan banget',
        'keren abis','keren banget sih',
        'top banget','top abis','top parah',
        'pengen banget punya','pengen punya banget',
        'pengen beli banget','mimpi punya','bermimpi punya',
        'idaman banget','idaman sekali','dambaan hati',
        'dambaan sejak dulu','mimpi jadi nyata','impian jadi nyata',
        'favorit banget','favorit sekali','favoritku banget',
        'kesayangan banget','paling suka','paling favorit',
        'love banget','love sekali','love parah',
        'cinta banget','cinta sekali',
        'suka banget sih','suka parah','sukaaa banget',
        'wajib punya banget','wajib beli','harus punya',
        'harus beli','tidak sabar punya','tidak sabar beli',
    ],
    'TERKEJUT': [
        'kaget','astaga','wow','heran','ternyata','anjir','waduh',
        'lah','loh','kok bisa','masa','serius','beneran','sumpah',
        'tidak nyangka','tak disangka','di luar dugaan','mengejutkan',
        'kejutan','shock','terkejut','kaget banget','wow banget',
        'gila','gilaa','gokil','gokill','keren abis','keren parah',
        'wah','wih','cihuy','gila sih','gila banget','parah sih',
        'keren sih',
        'tidak nyangka banget','di luar ekspektasi',
        'di luar perkiraan','di luar nalar','tidak kepikiran',
        'tidak terpikir','tidak kebayang','tidak kebayang banget',
        'kok bisa ya','masa iya sih','serius banget','serius nih',
        'beneran nih','sumpah kaget','sumpah keren','sumpah gila',
        'astaga banget','waduh kaget','waduh parah','waduh keren',
        'wow keren','wow mantap','wow hebat','wow banget sih',
        'shock banget','shock parah','terkejut banget',
        'kaget parah','kaget abis','tidak percaya','tidak percaya banget',
        'surprise','surprised','unexpected','unbelievable',
        'incredible','amazing','wow amazing',
    ],
}

ASPECT_LEXICON = {
    'PERFORMA_BATERAI': [
        'speed','kecepatan','jarak','kpj','km/jam','shockbreaker','rem',
        'mesin','empuk','suara','tarikan','kencang','awet','torsi',
        'tanjakan','akselerasi','tenaga','responsif','handling','manuver',
        'stabil','getaran','halus','lancar','berat','ringan','cepet',
        'kebut','ngebut','balap','touring','jarak jauh','daya tahan',
        'power','performa','kualitas mesin','suara mesin','getar',
        'baterai','batre','soh','soc','lithium','lfp','sla','kapasitas',
        'daya','charge cycle','umur baterai','drop','degradasi','isi',
        'penuh','kosong','habis','lowbat','boros','jarak tempuh',
        'km','kilometer','baterai awet','baterai cepat habis',
        'charging cycle','siklus','kesehatan baterai',
    ],
    'KEMUDAHAN_CHARGING': [
        'charger','charge','cas','ngecas','colokan','swap','swapping',
        'mcb','fast charging','kabel','portable','watt','kwh','steker',
        'pengisian','daya listrik','isi ulang','colok','stop kontak',
        'slow charging','waktu cas','durasi cas','kecepatan cas',
        'praktis','ribet','gampang','mudah','susah','sulit',
        'aplikasi','fitur','smart','keyless','start','mode','sensor',
        'koneksi','bluetooth','gps','alarm','remote','kunci',
        'tombol','layar','display','digital','indikator',
        'panel','dashboard','kontrol','sederhana','simpel',
    ],
    'HARGA_SUBSIDI': [
        'harga','murah','mahal','biaya','sewa','cicilan','uang','bayar',
        'pajak','ongkos','irit','dp','angsuran','otr','potongan',
        'subsidi','insentif','bantuan','diskon','hemat','nilai jual',
        'resale','depresiasi','investasi','worth','layak','terjangkau',
        'budget','dana','kredit','leasing','cash','tunai',
        'gratis','free','bonus','promo','cashback','voucher',
        'harga jual','harga beli','harga pasaran','harga murah',
    ],
    'INFRASTRUKTUR': [
        'spklu','stasiun','charging station','stasiun pengisian',
        'tempat cas','tempat isi ulang','charging point',
        'ketersediaan','jarang','banyak','sedikit','tersedia',
        'dimana','lokasi','tempat','dekat','jauh',
        'dealer','diler','showroom','toko','gerai','outlet',
        'cabang','jaringan','kantor','pusat','daerah',
        'kota','provinsi','wilayah','jangkauan','jangkau',
        'komunitas','club','community','event','pameran','festival',
        'gathering','kopdar','meet up','rally',
        'bengkel','tempat servis','workshop','garasi',
        'infrastruktur','sarana','fasilitas','akses','aksesibilitas',
    ],
    'AFTERSALES': [
        'servis','service','purna jual','after sales','aftersales',
        'perawatan','maintenance','tune up','perbaikan','reparasi',
        'montir','mekanik','teknisi','bengkel resmi','dealer resmi',
        'garansi','klaim','warranty','jaminan','asuransi',
        'ganti','tukar','retur','pengembalian',
        'sparepart','suku cadang','part','komponen','onderdil',
        'aksesoris','modifikasi','upgrade',
        'cs','customer service','pelayanan','layanan','service center',
        'sales','respon','responsif','ramah','cepat','lama',
        'lambat','anti','booking','reservasi','appointment',
        'plat','stnk','pbpk','pajak tahunan','perpanjang',
        'indent','pre order','pengiriman','delivery','pengantaran',
        'layanan purna jual','kualitas layanan','kepuasan',
        'keluhan','komplain','masalah','problem','kendala',
    ],
}

EMOTION_PRIORITY = ['MARAH','SEDIH','TAKUT','SENANG','CINTA','TERKEJUT','NETRAL']
ASPECT_PRIORITY  = ['PERFORMA_BATERAI','KEMUDAHAN_CHARGING','HARGA_SUBSIDI',
                    'INFRASTRUKTUR','AFTERSALES']

# Validasi
assert set(LEXICON_EV.keys()).issubset(set(EMOSI_LIST))
assert set(ASPECT_LEXICON.keys()).issubset(set(ASPECT_LIST))

# --- REVISI: loop seluruh ASPECT_PRIORITY agar AFTERSALES ikut dicek ---
def weak_label(text):
    t = text.lower()
    emo = 'NETRAL'
    for e in EMOTION_PRIORITY[:-1]:   # exclude NETRAL fallback
        if any(k in t for k in LEXICON_EV.get(e, [])):
            emo = e
            break

    asp = 'INFRASTRUKTUR'             # fallback
    for a in ASPECT_PRIORITY:         # semua 5 aspek sesuai prioritas
        if any(k in t for k in ASPECT_LEXICON.get(a, [])):
            asp = a
            break
    return emo, asp

n_emo_kw = sum(len(v) for v in LEXICON_EV.values())
n_asp_kw = sum(len(v) for v in ASPECT_LEXICON.values())
print(f"✅ Lexicon ready. Emosi: {len(LEXICON_EV)} kelas, {n_emo_kw} kata. "
      f"Aspek: {len(ASPECT_LEXICON)} kelas, {n_asp_kw} kata.")

# --- REVISI: simpan statistik lexicon untuk §3.2.3 dan Lampiran A ---
lexicon_stats = {
    'n_emotion_classes':  len(LEXICON_EV),
    'n_emotion_keywords': int(n_emo_kw),
    'n_aspect_classes':   len(ASPECT_LEXICON),
    'n_aspect_keywords':  int(n_asp_kw),
    'per_emotion':        {k: len(v) for k, v in LEXICON_EV.items()},
    'per_aspect':         {k: len(v) for k, v in ASPECT_LEXICON.items()},
}
with open(RESULT_DIR / 'lexicon_stats.json', 'w') as f:
    json.dump(lexicon_stats, f, indent=2)
print(json.dumps(lexicon_stats, indent=2))



# ======================================================================
# [original notebook cell index 9]
# ======================================================================
# =====================================================================
# CELL 04b — PATCH Option B: reorder priority + tambah keyword
# =====================================================================
# Jalankan SETELAH Cell 04 dan SEBELUM Cell 07 di-rerun.
# Cell ini TIDAK mengubah data, hanya memodifikasi dictionary lexicon
# yang sudah ada di memori + urutan prioritas emosi.

# ---------------------------------------------------------------------
# Fix 1 — Reorder prioritas emosi (CINTA didahulukan dari SENANG)
# ---------------------------------------------------------------------
# Alasan: kata 'keren', 'suka', 'sayang' saat ini ada di SENANG dan CINTA
# sehingga semua teks yang mengandung kata-kata ini selalu jatuh ke SENANG.
# Dengan memindah CINTA sebelum SENANG, sinyal afektif yang lebih kuat
# (cinta, bangga, idaman) diprioritaskan tanpa mengorbankan SENANG
# (yang masih punya 'bagus', 'mantap', 'murah', 'canggih', dst).
EMOTION_PRIORITY = ['MARAH','SEDIH','TAKUT','CINTA','SENANG','TERKEJUT','NETRAL']

# ---------------------------------------------------------------------
# Fix 2 — Tambah keyword CINTA (target: 2,3% → ≥5%)
# ---------------------------------------------------------------------
CINTA_ADD = [
    # Keinginan kuat
    'jadi pengen', 'jadi pengen beli', 'auto pengen', 'auto beli',
    'auto ngiler', 'auto ngelirik',
    # Kebanggaan produk lokal
    'motor idaman', 'bikin bangga', 'jadi bangga', 'sungguh bangga',
    'bangga banget', 'bangga punya',
    'produk dalam negeri bangga', 'dukung produk lokal',
    'support produk lokal', 'support lokal',
    'akhirnya indonesia bisa', 'anak bangsa bisa',
    # Ekspresi cinta
    'cinta mati', 'favorit sejati', 'favorit banget',
    'langsung cinta', 'jatuh cinta',
    # Slang penguat
    'keren pol', 'keren parah', 'kece pol',
    'cakep pol', 'top pol',
    # Impian
    'mimpi banget', 'mimpi punya', 'impian banget',
    'pengen banget punya', 'wajib punya',
    'ini baru keren', 'ini baru motor',
    'gila keren', 'gilaa keren',
]
LEXICON_EV['CINTA'].extend(CINTA_ADD)

# ---------------------------------------------------------------------
# Fix 3 — Tambah keyword TAKUT (target: 3,7% → ≥5%)
# ---------------------------------------------------------------------
TAKUT_ADD = [
    'deg degan', 'deg-degan', 'ngeri banget', 'serem banget',
    'horor banget', 'ga berani', 'gak berani', 'tidak berani',
    'hati hati banget', 'hati-hati banget',
    'perlu waspada banget', 'waspada banget',
    'takut banget', 'takut mati', 'takut meledak',
    'takut kebakaran', 'takut kehabisan',
]
LEXICON_EV['TAKUT'].extend(TAKUT_ADD)

# ---------------------------------------------------------------------
# Fix 4 — Tambah keyword AFTERSALES (target: 4,3% → ≥5%)
# ---------------------------------------------------------------------
AFTERSALES_ADD = [
    'purna jual bagus', 'purna jual jelek',
    'pelayanan bagus', 'pelayanan jelek',
    'service bagus', 'service jelek',
    'respon cepat', 'respon lambat',
    'klaim gampang', 'klaim susah',
    'garansi jelas', 'garansi tidak jelas',
    'suku cadang langka', 'suku cadang mahal',
    'sparepart langka', 'sparepart mahal',
    'dealer ramah', 'dealer jutek',
    'montir ramah', 'montir jutek',
    'cs ramah', 'cs jutek',
]
ASPECT_LEXICON['AFTERSALES'].extend(AFTERSALES_ADD)

# ---------------------------------------------------------------------
# Dedup dalam setiap list (agar tidak ada keyword dobel)
# ---------------------------------------------------------------------
for _k in LEXICON_EV:
    LEXICON_EV[_k] = list(dict.fromkeys(LEXICON_EV[_k]))
for _k in ASPECT_LEXICON:
    ASPECT_LEXICON[_k] = list(dict.fromkeys(ASPECT_LEXICON[_k]))

# ---------------------------------------------------------------------
# Ringkasan perubahan
# ---------------------------------------------------------------------
print("✅ Cell 04b selesai — lexicon ter-patch.")
print(f"   Priority baru : {EMOTION_PRIORITY}")
print(f"   CINTA         : +{len(CINTA_ADD):>2} kw → total {len(LEXICON_EV['CINTA'])}")
print(f"   TAKUT         : +{len(TAKUT_ADD):>2} kw → total {len(LEXICON_EV['TAKUT'])}")
print(f"   AFTERSALES    : +{len(AFTERSALES_ADD):>2} kw → total {len(ASPECT_LEXICON['AFTERSALES'])}")
