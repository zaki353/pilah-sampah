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
SARAN = {
    'B3': (st.error, 'Pisahkan di wadah khusus. Jangan dibakar atau dicampur sampah lain.'),
    'Organik': (st.success, 'Masukkan ke wadah organik. Bisa dijadikan kompos.'),
    'Anorganik': (st.warning, 'Bersihkan dan keringkan, lalu setor ke bank sampah.'),
    'Residu': (st.info, 'Buang ke wadah residu.'),
}

st.set_page_config(page_title='Pilah Sampah', page_icon='♻️')

@st.cache_resource
def muat():
    model = tf.keras.models.load_model('model_sampah.keras', compile=False)
    with open('kelas.json') as f:
        return model, json.load(f)

st.title('Pilah Sampah')
st.write('Kenali jenis sampah dari foto dan cari tahu wadahnya, terutama sampah B3.')

sumber = st.radio('Sumber foto', ['Unggah foto', 'Kamera'], horizontal=True)
if sumber == 'Kamera':
    berkas = st.camera_input('Potret satu jenis sampah')
else:
    berkas = st.file_uploader('Pilih foto', type=['jpg', 'jpeg', 'png', 'webp'])

if berkas:
    model, kelas = muat()
    img = ImageOps.exif_transpose(Image.open(berkas)).convert('RGB')
    if sumber == 'Unggah foto':
        st.image(img)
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
        st.info('**Belum yakin, periksa manual.** Coba foto lebih dekat, satu jenis saja.')
    else:
        kotak, saran = SARAN[kategori]
        kotak(f'**Sampah {kategori}** (keyakinan {yakin:.1f}%). {saran}')

    st.subheader('Tiga kemungkinan teratas')
    for j in np.argsort(p)[::-1][:3]:
        st.progress(float(min(p[j], 1.0)), text=f'{info[j][0]}: {p[j] * 100:.1f}%')
