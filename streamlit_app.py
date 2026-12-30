import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

AMBANG = 70

# nama kelas: (nama Indonesia, kategori)
INFO = {
    'battery': ('Baterai / aki', 'B3'), 'medicine': ('Obat', 'B3'), 'lamp': ('Lampu', 'B3'),
    'biological': ('Sisa organik', 'Organik'),
    'cardboard': ('Kardus', 'Anorganik'), 'paper': ('Kertas', 'Anorganik'),
    'plastic': ('Plastik', 'Anorganik'), 'glass': ('Kaca', 'Anorganik'),
    'metal': ('Logam', 'Anorganik'), 'clothes': ('Pakaian', 'Anorganik'),
    'shoes': ('Sepatu', 'Anorganik'), 'trash': ('Sampah lain', 'Residu'),
}
# kategori: (warna latar, warna teks, saran)
WADAH = {
    'Organik': ('#2e7d32', '#ffffff', 'Masukkan ke wadah organik. Bisa dijadikan kompos.'),
    'Anorganik': ('#f2b705', '#231a00', 'Bersihkan dan keringkan, lalu setor ke bank sampah.'),
    'B3': ('#c62828', '#ffffff', 'Pisahkan di wadah khusus. Jangan dibakar atau dicampur sampah lain.'),
    'Residu': ('#5c636a', '#ffffff', 'Buang ke wadah residu.'),
}

st.set_page_config(page_title='Pilah Sampah', page_icon='♻️', layout='wide')

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
.block-container {max-width: 1040px; padding-top: 3.5rem;}
.ps {font-family: 'Plus Jakarta Sans', sans-serif;}
.spanduk {background:#12372a; border-radius:22px; padding:34px 36px;}
.spanduk .judul {color:#fff; font-size:clamp(34px,6vw,56px); font-weight:800; line-height:1.1;}
.spanduk .sub {color:#d7eadf; font-size:17px; margin-top:8px;}
.tong-baris {display:grid; grid-template-columns:repeat(4,1fr); gap:10px; margin:18px 0 26px;}
.tong {border-radius:8px 8px 18px 18px; border-top:8px solid rgba(0,0,0,.28);
       padding:16px 6px; text-align:center; font-weight:800; font-size:15px;}
.redup {opacity:.28;}
.kartu {border-radius:22px; padding:28px;}
.kartu .besar {font-size:38px; font-weight:800; line-height:1.15;}
.kartu .kecil {font-size:16px; margin-top:10px; line-height:1.5;}
.kosong {border:2px dashed #8a948e; color:inherit;}
/* tema dashboard */
.stApp {background:linear-gradient(180deg,#e3f1e6 0%,#f6faf6 45%,#ffffff 100%);}
header[data-testid="stHeader"] {background:transparent;}
section[data-testid="stSidebar"] {background:#12372a;}
section[data-testid="stSidebar"] * {color:#eaf5ee;}
.spanduk {background:linear-gradient(120deg,#0f2f24,#1f6b4a); box-shadow:0 14px 34px rgba(18,55,42,.25);}
div[data-testid="stMetric"] {background:#fff; border:1px solid #d5e6da; border-radius:16px; padding:14px 18px;}
div[data-testid="stFileUploader"], div[data-testid="stCameraInput"] {background:#fff; border-radius:18px; padding:14px; border:1px solid #d5e6da;}
div[data-testid="stImage"] img {border-radius:18px;}
.kosong {background:#fff !important; border-color:#9dbfa9;}
</style>""", unsafe_allow_html=True)

def tong(aktif=None):
    isi = ''.join(
        f'<div class="tong {"" if aktif in (None, k) else "redup"}" style="background:{bg};color:{fg}">{k}</div>'
        for k, (bg, fg, _) in WADAH.items())
    return f'<div class="ps tong-baris">{isi}</div>'

def kartu(judul, isi, bg='transparent', fg='inherit', kelas=''):
    return (f'<div class="ps kartu {kelas}" style="background:{bg};color:{fg}">'
            f'<div class="besar">{judul}</div><div class="kecil">{isi}</div></div>')

@st.cache_resource
def muat():
    model = tf.keras.models.load_model('model_sampah.keras', compile=False)
    with open('kelas.json') as f:
        return model, json.load(f)

riwayat = st.session_state.setdefault('riwayat', {})

with st.sidebar:
    st.header('♻️ Pilah Sampah')
    st.subheader('Cara pakai')
    st.markdown('1. Unggah atau potret sampah.\n2. Lihat tong yang menyala.\n3. Buang sesuai sarannya.')
    st.subheader('Contoh isi tong')
    st.markdown('**Organik:** sisa makanan, daun.\n\n**Anorganik:** plastik, kertas, kaca, logam.\n\n'
                '**B3:** baterai, aki, obat, lampu.\n\n**Residu:** sampah yang sulit didaur ulang.')

st.markdown('<div class="ps spanduk"><div class="judul">Pilah Sampah</div>'
            '<div class="sub">Foto sampahmu, lalu lihat harus masuk tong yang mana.</div></div>',
            unsafe_allow_html=True)
baris_tong = st.empty()
baris_tong.markdown(tong(), unsafe_allow_html=True)

angka = st.empty()
kiri, kanan = st.columns(2, gap='large')
with kiri:
    sumber = st.radio('Sumber foto', ['Unggah foto', 'Kamera'], horizontal=True)
    if sumber == 'Kamera':
        berkas = st.camera_input('Potret satu jenis sampah')
    else:
        berkas = st.file_uploader('Pilih foto', type=['jpg', 'jpeg', 'png', 'webp'])
    if berkas:
        img = ImageOps.exif_transpose(Image.open(berkas)).convert('RGB')
        if sumber == 'Unggah foto':
            st.image(img)

with kanan:
    if not berkas:
        st.markdown(kartu('Hasil muncul di sini', 'Foto satu jenis sampah dari dekat, di latar polos dan terang.',
                          kelas='kosong'), unsafe_allow_html=True)
    else:
        with st.spinner('Memeriksa foto...'):
            model, kelas = muat()
            kecil = ImageOps.pad(img, (224, 224), color=(255, 255, 255))
            x = preprocess_input(np.expand_dims(np.array(kecil, dtype='float32'), 0))
            p = model.predict(x, verbose=0)[0]

        info = [INFO.get(k, (k, 'Residu')) for k in kelas]
        total = {}
        for (_, k), v in zip(info, p):
            total[k] = total.get(k, 0) + float(v)
        kategori = max(total, key=total.get)
        yakin = total[kategori] * 100

        if yakin < AMBANG:
            st.markdown(kartu('Belum yakin', 'Periksa manual, atau foto lebih dekat dengan satu jenis saja.',
                              kelas='kosong'), unsafe_allow_html=True)
        else:
            bg, fg, saran = WADAH[kategori]
            baris_tong.markdown(tong(kategori), unsafe_allow_html=True)
            st.markdown(kartu(f'Sampah {kategori}', f'Keyakinan {yakin:.1f}%<br>{saran}', bg, fg),
                        unsafe_allow_html=True)

        kunci = berkas.getvalue()
        riwayat[hash(kunci)] = {
            'Kategori': kategori if yakin >= AMBANG else 'Belum yakin',
            'Jenis': info[int(np.argmax(p))][0],
            'Keyakinan kategori': f'{yakin:.1f}%',
        }

        st.subheader('Tiga kemungkinan teratas')
        for j in np.argsort(p)[::-1][:3]:
            st.progress(float(min(p[j], 1.0)), text=f'{info[j][0]}: {p[j] * 100:.1f}%')

with angka.container():
    a, b, c = st.columns(3)
    a.metric('Foto diperiksa', len(riwayat))
    b.metric('Sampah B3', sum(r['Kategori'] == 'B3' for r in riwayat.values()))
    c.metric('Perlu dicek manual', sum(r['Kategori'] == 'Belum yakin' for r in riwayat.values()))

if riwayat:
    st.subheader('Riwayat pemeriksaan')
    st.dataframe(list(riwayat.values())[::-1], hide_index=True)
