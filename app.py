import streamlit as st
import math
import random
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# =====================================================
# SESSION STATE
# =====================================================
if "locked" not in st.session_state:
    st.session_state.locked = False
if "df" not in st.session_state:
    st.session_state.df = None
if "labels" not in st.session_state:
    st.session_state.labels = None
if "clusters" not in st.session_state:
    st.session_state.clusters = None
if "data_2d" not in st.session_state:
    st.session_state.data_2d = None
if "centroids_2d" not in st.session_state:
    st.session_state.centroids_2d = None

# =====================================================
# KONFIGURASI HALAMAN
# =====================================================
st.set_page_config(
    page_title="Prototipe Segmentasi Anak Putus Sekolah",
    layout="wide"
)

st.title("📊 Prototipe Segmentasi Anak Putus Sekolah")
st.markdown(
    "Aplikasi web interaktif untuk melakukan segmentasi anak putus sekolah "
    "menggunakan algoritma **K-Means Clustering**."
)
st.divider()

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.header("⚙️ Pengaturan")

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset CSV (tanpa header, numerik)",
    type=["csv"]
)

K = st.sidebar.slider(
    "Jumlah Cluster (K)",
    min_value=2,
    max_value=8,
    value=4,
    disabled=st.session_state.locked
)

MAX_ITER = 100

if st.session_state.locked:
    st.sidebar.warning("🔒 Hasil klaster sudah dikunci")

# =====================================================
# FUNGSI K-MEANS (ASLI – TIDAK DIUBAH)
# =====================================================
def euclidean(a, b):
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(len(a))))

def init_centroids(data, k):
    return [data[i][:] for i in random.sample(range(len(data)), k)]

def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    labels = []
    for idx, point in enumerate(data):
        distances = [euclidean(point, c) for c in centroids]
        cidx = distances.index(min(distances))
        clusters[cidx].append((idx + 1, point))
        labels.append(cidx)
    return clusters, labels

def compute_centroids(clusters, dim):
    centroids = []
    for cluster in clusters:
        if not cluster:
            centroids.append([0] * dim)
        else:
            centroids.append(
                [sum(p[1][i] for p in cluster) / len(cluster) for i in range(dim)]
            )
    return centroids

def kategori_kerentanan(skor):
    if skor >= 0.60:
        return "Sangat Tinggi (Sangat Rentan)"
    elif skor >= 0.40:
        return "Tinggi (Rentan)"
    elif skor >= 0.30:
        return "Rendah (Sedikit Lebih Baik)"
    else:
        return "Sangat Rendah (Lebih Baik)"

# =====================================================
# DESKRIPSI CLUSTER (DISESUAIKAN PERSIS CONTOH)
# =====================================================
def deskripsi_cluster(skor, jumlah):
    if skor >= 0.60:
        return {
            "Ringkasan": f"""
📌 Ringkasan Cluster
• Jumlah Data : {jumlah}
• Skor Rata-rata : {skor:.2f}
• Tingkat Kerentanan : Sangat Tinggi (Sangat Rentan)
""",
            "Karakteristik": """
• Pendidikan: rendah  
• Pekerjaan: tidak stabil  
• Penghasilan: rendah  
• Anggota keluarga: relatif besar  
• Tempat tinggal: tidak layak huni
""",
            "Tingkat": f"Skor kerentanan {skor:.2f} → Sangat Tinggi (Sangat Rentan)",
            "Penyebab": """
• Ketidakstabilan pendapatan orang tua  
• Pendidikan orang tua rendah  
• Tingginya beban ekonomi keluarga  
• Anak berpotensi bekerja membantu ekonomi keluarga
""",
            "Solusi": """
• Bantuan sosial prioritas (PKH, beasiswa)  
• Perbaikan rumah tidak layak huni (RTLH)  
• Intervensi terpadu sekolah–kelurahan–dinas sosial  
• Pendampingan keluarga intensif  
• Pemberdayaan ekonomi keluarga  
• Konseling Pendidikan
"""
        }

    elif skor >= 0.40:
        return {
            "Ringkasan": f"""
📌 Ringkasan Cluster
• Jumlah Data : {jumlah}
• Skor Rata-rata : {skor:.2f}
• Tingkat Kerentanan : Tinggi (Rentan)
""",
            "Karakteristik": """
• Pendidikan: rendah  
• Pekerjaan: tidak stabil  
• Penghasilan: rendah  
• Anggota keluarga: relatif besar  
• Tempat tinggal: masih layak namun tidak optimal
""",
            "Tingkat": f"Skor kerentanan {skor:.2f} → Tinggi (Rentan)",
            "Penyebab": """
• Ketidakstabilan pendapatan orang tua  
• Pendidikan orang tua rendah  
• Tingginya beban ekonomi keluarga  
• Anak berpotensi bekerja membantu ekonomi keluarga
""",
            "Solusi": """
• Bantuan finansial (beasiswa, subsidi sekolah)  
• Pelatihan keterampilan orang tua  
• Pendampingan keluarga rawan sosial ekonomi  
• Intervensi sekolah: home visit & monitoring
"""
        }

    elif skor >= 0.30:
        return {
            "Ringkasan": f"""
📌 Ringkasan Cluster
• Jumlah Data : {jumlah}
• Skor Rata-rata : {skor:.2f}
• Tingkat Kerentanan : Rendah (Sedikit Lebih Baik)
""",
            "Karakteristik": """
• Pendidikan: nilai normalisasi tinggi (pendidikan orang tua rendah)  
• Pekerjaan: cukup stabil  
• Penghasilan: cukup untuk kebutuhan dasar  
• Anggota keluarga: jumlah tanggungan sedang  
• Tempat tinggal: cukup layak
""",
            "Tingkat": f"Skor kerentanan {skor:.2f} → Rendah (Sedikit Lebih Baik)",
            "Penyebab": """
• Pendidikan orang tua rendah → kurang perhatian belajar anak  
• Motivasi pendidikan keluarga belum kuat  
• Kurangnya keterlibatan dalam kegiatan sekolah
""",
            "Solusi": """
• Program motivasi pendidikan & bimbingan belajar  
• Edukasi orang tua tentang pentingnya pendidikan  
• Penguatan peran wali kelas & guru BK  
• Akses kegiatan ekstrakurikuler
"""
        }

    else:
        return {
            "Ringkasan": f"""
📌 Ringkasan Cluster
• Jumlah Data : {jumlah}
• Skor Rata-rata : {skor:.2f}
• Tingkat Kerentanan : Sangat Rendah (Lebih Baik)
""",
            "Karakteristik": """
• Pendidikan: sangat rendah (pendidikan orang tua lebih baik)  
• Pekerjaan: relatif stabil  
• Penghasilan: cukup & mendukung pendidikan  
• Anggota keluarga: tanggungan sedang  
• Tempat tinggal: cukup layak
""",
            "Tingkat": f"Skor kerentanan {skor:.2f} → Sangat Rendah (Lebih Baik)",
            "Penyebab": """
• Motivasi belajar anak menurun karena lingkungan  
• Kurangnya pengawasan pendidikan  
• Perubahan ekonomi mendadak (misalnya PHK orang tua)
""",
            "Solusi": """
• Monitoring berkala di sekolah  
• Program penguatan motivasi belajar & konseling  
• Pelibatan orang tua melalui parenting education  
• Penguatan ketahanan keluarga & pemberdayaan masyarakat
"""
        }

# =====================================================
# LOAD DATASET
# =====================================================
if uploaded_file is not None:
    df_raw = pd.read_csv(uploaded_file, header=None)

    dataset = []
    for _, row in df_raw.iterrows():
        try:
            dataset.append([float(x) for x in row.tolist()])
        except:
            continue

    if len(dataset) == 0:
        st.error("❌ Dataset tidak valid (harus numerik semua).")
        st.stop()

    dim = len(dataset[0])
    dataset = [row for row in dataset if len(row) == dim]
    df = pd.DataFrame(dataset)

    st.success(f"📁 Dataset dimuat: {len(df)} data, {dim} variabel")

    if not st.session_state.locked:
        if st.button("🚀 Proses K-Means"):
            random.seed(42)
            centroids = init_centroids(dataset, K)

            for _ in range(MAX_ITER):
                clusters, labels = assign_clusters(dataset, centroids)
                new_centroids = compute_centroids(clusters, dim)
                if centroids == new_centroids:
                    break
                centroids = new_centroids

            pca = PCA(n_components=2)
            st.session_state.data_2d = pca.fit_transform(dataset)
            st.session_state.centroids_2d = pca.transform(centroids)

            st.session_state.df = df
            st.session_state.labels = labels
            st.session_state.clusters = clusters
            st.session_state.locked = True

# =====================================================
# TAMPILKAN HASIL
# =====================================================
if st.session_state.locked:
    df = st.session_state.df
    labels = st.session_state.labels
    data_2d = st.session_state.data_2d
    centroids_2d = st.session_state.centroids_2d

    hasil = df.copy()
    hasil["Cluster"] = [l + 1 for l in labels]

    st.subheader("🎯 Analisis Cluster")

    cluster_scores = []
    kategori_scores = []
    for i in range(1, K + 1):
        skor = hasil[hasil["Cluster"] == i].drop(columns=["Cluster"]).values.mean()
        cluster_scores.append(skor)
        kategori_scores.append(kategori_kerentanan(skor))

    # ===== BAR CHART =====
    fig_bar, ax_bar = plt.subplots(figsize=(8.5, 4.8))
    bars = ax_bar.bar(range(1, K + 1), cluster_scores, edgecolor='black')

    for bar, score in zip(bars, cluster_scores):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"{score:.2f}",
            ha='center',
            fontsize=10,
            fontweight='bold'
        )

    ax_bar.set_ylabel("Skor Kerentanan")
    ax_bar.set_title("Skor Kerentanan Anak Putus Sekolah per Cluster")
    ax_bar.grid(axis='y', linestyle='--', alpha=0.5)
    st.pyplot(fig_bar)

    # ================== PILIH CLUSTER ==================
    cluster_idx = st.selectbox("Pilih Cluster:", range(1, K + 1))
    df_cluster = hasil[hasil["Cluster"] == cluster_idx]
    skor = df_cluster.drop(columns=["Cluster"]).values.mean()
    deskripsi = deskripsi_cluster(skor, len(df_cluster))

    # ================== PCA ==================
    st.subheader("📈 PCA Scatter Plot Semua Cluster (Highlight Terpilih)")
    fig_pca, ax_pca = plt.subplots(figsize=(7, 5))

    for i in range(K):
        pts = data_2d[[j for j in range(len(labels)) if labels[j] == i]]
        if i + 1 == cluster_idx:
            ax_pca.scatter(pts[:, 0], pts[:, 1], s=120, alpha=1)
        else:
            ax_pca.scatter(pts[:, 0], pts[:, 1], s=60, alpha=0.2)

    ax_pca.scatter(
        centroids_2d[:, 0],
        centroids_2d[:, 1],
        marker="*",
        s=350,
        c="black"
    )

    ax_pca.set_xlabel("PCA 1")
    ax_pca.set_ylabel("PCA 2")
    st.pyplot(fig_pca)

    # ================== DESKRIPSI ==================
    st.markdown(f"""
<hr style="margin-top:40px;margin-bottom:30px">

<div style="font-size:20px; line-height:1.8">
{deskripsi["Ringkasan"]}
</div>

<h2>🧬 Karakteristik Cluster</h2>
<div style="font-size:18px; line-height:1.8">
{deskripsi["Karakteristik"]}
</div>

<h2>⚠️ Tingkat Kerentanan</h2>
<div style="font-size:18px; font-weight:600">
{deskripsi["Tingkat"]}
</div>

<h2>⚠️ Penyebab Potensial Anak Putus Sekolah</h2>
<div style="font-size:18px; line-height:1.8">
{deskripsi["Penyebab"]}
</div>

<h2>💡 Solusi dan Rekomendasi Kebijakan</h2>
<div style="font-size:18px; line-height:1.8">
{deskripsi["Solusi"]}
</div>
""", unsafe_allow_html=True)

    # ================== DOWNLOAD ==================
    st.subheader("⬇️ Unduh Anggota Cluster")
    st.download_button(
        label=f"📥 Unduh Data Cluster {cluster_idx} (CSV)",
        data=df_cluster.to_csv(index=False).encode("utf-8"),
        file_name=f"anggota_cluster_{cluster_idx}.csv",
        mime="text/csv"
    )
