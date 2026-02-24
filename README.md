# projectLemon8

Lemon8 Insight Studio adalah proyek end-to-end untuk:
- data cleaning dan labeling ulasan Lemon8,
- balancing data dengan upsampling,
- training 5 model transformer Bahasa Indonesia,
- evaluasi model all-in (confusion matrix, ROC-AUC, PR curve, class metrics, confidence distribution, training/eval curve),
- dashboard analitik bisnis yang eye-catching di Gradio.

## 1) Tampilan Aplikasi

### Prediksi Model
![Prediksi Model](docs/screenshots/01_home_prediksi.png)

### Dashboard Analitik
![Dashboard Analitik](docs/screenshots/02_dashboard_analitik.png)

### Evaluasi Model (All-in)
![Evaluasi Model](docs/screenshots/03_evaluasi_model.png)

## 2) Introduction (dengan sitasi nama, tahun)

Analisis sentimen dalam lima tahun terakhir bergerak dari pendekatan fitur manual menuju representasi kontekstual end-to-end. Pergeseran ini membuat model lebih peka terhadap makna implisit, ironi ringan, dan variasi bahasa pengguna. Dampaknya terasa langsung pada kualitas pemetaan kebutuhan pelanggan dari review digital. Tren ini konsisten pada studi pemetaan lanskap metodologi modern (Birjali, 2021; Wankhade et al., 2022).

Selain peningkatan performa, literatur juga menekankan pentingnya validitas metodologis saat model dievaluasi. Perbedaan skema anotasi, teknik sampling, dan desain eksperimen bisa mengubah kesimpulan secara signifikan. Karena itu, hasil model tidak cukup dilihat dari skor agregat saja, tetapi juga dari robustness evaluasinya. Perspektif ini diperkuat oleh kajian komparatif dan tertiary review terbaru (Ligthart, 2021; Shaik et al., 2023).

Dalam konteks bisnis, analisis sentimen bernilai saat mampu diterjemahkan menjadi keputusan produk yang konkret. Model yang akurat namun tidak stabil lintas segmen sering menghasilkan insight yang menyesatkan. Oleh karena itu, interpretasi hasil perlu mempertimbangkan domain, kanal, dan tujuan pemakaian. Pendekatan yang menyeimbangkan akurasi dan kegunaan praktis makin ditekankan di riset aplikasi pemasaran (Hartmann et al., 2023; Catelli et al., 2022).

Model berbasis transformer menunjukkan keunggulan karena mampu menangkap dependensi panjang pada teks ulasan. Arsitektur hybrid yang menggabungkan transformer dengan komponen sekuensial juga banyak dipakai untuk memperbaiki sensitivitas kelas. Pola ini relevan untuk data aplikasi yang memiliki campuran opini singkat dan kalimat naratif. Bukti empirisnya terlihat konsisten pada eksperimen RoBERTa dan studi benchmarking model transformer sosial media (Tan et al., 2022; Kokab et al., 2022).

Kinerja model juga ditentukan oleh kualitas preprocessing, terutama pada data pengguna yang noisy. Normalisasi teks, penanganan simbol, serta konsistensi tokenisasi memengaruhi kestabilan generalisasi model. Dalam skenario multilingual, keputusan preprocessing bisa berdampak lebih besar daripada perubahan arsitektur. Hal tersebut telah dibuktikan pada evaluasi lintas bahasa dan studi fine-tuning berbasis BERT (Pota et al., 2021; Prottasha et al., 2022).

Pada praktik implementasi, fine-tuning yang tepat dapat memberikan peningkatan besar walau dataset relatif terbatas. Strategi ini efektif ketika label domain jelas dan objective klasifikasi dirumuskan secara tegas. Untuk use case produk digital, pendekatan BERT memberi kompromi baik antara biaya komputasi dan kualitas prediksi. Hasil serupa dilaporkan pada studi tweet sentiment dan sistem hybrid BERT produksi (Bello et al., 2023; Talaat et al., 2023).

Tren paling baru mengarah ke skenario lintas bahasa dan lintas budaya yang lebih kompleks. Model tidak hanya dituntut akurat, tetapi juga konsisten saat dihadapkan pada idiom lokal dan campuran bahasa. Tantangan ini sangat relevan untuk platform komunitas dengan user-generated content beragam. Riset terbaru menunjukkan pendekatan ensemble dan multilingual transformer memberi hasil menjanjikan (Miah et al., 2024; Nazir et al., 2025).

Dataset ulasan modern juga makin didominasi short text yang ambigu dan sangat kontekstual. Pada kondisi ini, model perlu membedakan sinyal sentimen halus dari noise percakapan sehari-hari. Evaluasi multiclass menjadi penting karena kategori bisnis sering tidak cukup direpresentasikan oleh label positif-negatif saja. Pendekatan BERT generasi baru untuk short text dan tuning agresif mendukung kebutuhan tersebut (Yang et al., 2025; Das et al., 2025).

Isu ketidakseimbangan kelas menjadi salah satu faktor utama yang menurunkan keadilan prediksi. Jika tidak ditangani, model cenderung bias pada label mayoritas dan melemah pada sinyal minoritas yang justru bernilai bisnis tinggi. Teknik balancing seperti random oversampling masih relevan ketika digabungkan dengan fine-tuning yang terkontrol. Bukti pada domain Bahasa Indonesia menunjukkan perbaikan performa yang nyata (Alfinsyah et al., 2025; Afuan et al., 2025).

Untuk konteks Indonesia, adaptasi model terhadap karakter bahasa lokal adalah langkah krusial. Campuran ragam formal, slang, dan istilah komunitas menuntut model yang fleksibel namun tetap terukur. Karena itu, pipeline yang baik harus menggabungkan data cleaning, balancing, training multi-model, dan evaluasi visual yang lengkap. Arah ini selaras dengan laporan terbaru pada e-commerce sentiment dan optimasi IndoBERT berbasis hybrid labeling (Widyananda et al., 2025; Adhim et al., 2025).

## 3) Ringkasan Data

- Sumber data utama training: `outputs/balanced_training_data.csv`
- Total data: **957**
- Label:
  - `AI Scanning`: 319
  - `Skin Detection`: 319
  - `Face Recognition`: 319
- Kolom utama: `content`, `score`, `at`, `word`, `aspect`

## 4) Model yang Dilatih (5 Transformer Bahasa Indonesia)

Model yang dibandingkan:
1. `indobenchmark/indobert-base-p1`
2. `indobenchmark/indobert-base-p2` (best)
3. `indolem/indobert-base-uncased`
4. `cahya/bert-base-indonesian-522M`
5. `cahya/roberta-base-indonesian-522M`

Hasil evaluasi (`outputs/model_metrics.json`):

| Model | Eval Accuracy | Eval F1 Macro | Eval F1 Weighted |
|---|---:|---:|---:|
| indobenchmark/indobert-base-p1 | 0.9688 | 0.9684 | 0.9684 |
| indobenchmark/indobert-base-p2 | **0.9688** | **0.9686** | **0.9686** |
| indolem/indobert-base-uncased | 0.9583 | 0.9579 | 0.9579 |
| cahya/bert-base-indonesian-522M | 0.9635 | 0.9632 | 0.9632 |
| cahya/roberta-base-indonesian-522M | 0.9583 | 0.9581 | 0.9581 |

## 5) Fitur Dashboard dan Evaluasi

### Dashboard Analitik
- KPI insight bisnis
- Distribusi label
- Tema dominan
- Delight drivers
- Pain points
- Opportunity matrix
- Timeline percakapan
- Wordcloud insight

### Evaluasi Model All-in
- Confusion Matrix (Count)
- Confusion Matrix (Normalized)
- ROC-AUC multiclass (OvR)
- Precision-Recall Curve
- Precision/Recall/F1 per class
- Confidence distribution
- Training loss curve
- Eval loss curve
- Eval metrics curve (accuracy + F1)
- Learning rate schedule
- Perbandingan 5 model
- Tabel metrics per class
- Tabel sampel salah klasifikasi

## 6) Cara Menjalankan Gradio (Local)

```powershell
cd "D:\lemon 8 bu kania"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r outputs\hf_space\requirements.txt
set PORT=7899
python -u outputs\hf_space\app.py
```

Buka: `http://127.0.0.1:7899`

## 7) Struktur Folder Kunci

```text
pipeline_lemon8_transformers.py
lemon8_ml_research_ready (1).py
Lemon8 Olah Data New (2).xlsx
lemon 8 logo.png
outputs/
  balanced_training_data.csv
  Lemon8_Olah_Data_Cleaned_LLM.xlsx
  model_metrics.json
  best_model_info.json
  deploy_to_hf.py
  hf_space/
    app.py
    requirements.txt
docs/
  screenshots/
    01_home_prediksi.png
    02_dashboard_analitik.png
    03_evaluasi_model.png
```

## 8) Daftar Referensi (20 jurnal, 2021-2025)

1. Birjali, M., et al. (2021). *A comprehensive survey on sentiment analysis: Approaches, challenges and trends*. Knowledge-Based Systems. https://doi.org/10.1016/j.knosys.2021.107134  
2. Ligthart, A., et al. (2021). *Systematic reviews in sentiment analysis: a tertiary study*. Artificial Intelligence Review. https://doi.org/10.1007/s10462-021-09973-3  
3. Wankhade, M., et al. (2022). *A survey on sentiment analysis methods, applications, and challenges*. Artificial Intelligence Review. https://doi.org/10.1007/s10462-022-10144-1  
4. Shaik, T., et al. (2023). *Sentiment analysis and opinion mining on educational data: A survey*. Natural Language Processing Journal. https://doi.org/10.1016/j.nlp.2022.100003  
5. Hartmann, J., et al. (2023). *More than a Feeling: Accuracy and Application of Sentiment Analysis*. International Journal of Research in Marketing. https://doi.org/10.1016/j.ijresmar.2022.05.005  
6. Tan, K. L., et al. (2022). *RoBERTa-LSTM: A Hybrid Model for Sentiment Analysis With Transformer and Recurrent Neural Network*. IEEE Access. https://doi.org/10.1109/access.2022.3152828  
7. Pota, M., et al. (2021). *Multilingual evaluation of pre-processing for BERT-based sentiment analysis of tweets*. Expert Systems with Applications. https://doi.org/10.1016/j.eswa.2021.115119  
8. Prottasha, N. J., et al. (2022). *Transfer Learning for Sentiment Analysis Using BERT Based Supervised Fine-Tuning*. Sensors. https://doi.org/10.3390/s22114157  
9. Bello, A., et al. (2023). *A BERT Framework to Sentiment Analysis of Tweets*. Sensors. https://doi.org/10.3390/s23010506  
10. Catelli, R., et al. (2022). *Lexicon-Based vs. Bert-Based Sentiment Analysis: A Comparative Study in Italian*. Electronics. https://doi.org/10.3390/electronics11030374  
11. Kokab, S. T., et al. (2022). *Transformer-based deep learning models for the sentiment analysis of social media data*. Array. https://doi.org/10.1016/j.array.2022.100157  
12. Talaat, A. S., et al. (2023). *Sentiment analysis classification system using hybrid BERT models*. Journal of Big Data. https://doi.org/10.1186/s40537-023-00781-w  
13. Miah, M. S. U., et al. (2024). *A multimodal approach to cross-lingual sentiment analysis with ensemble of transformer and LLM*. Scientific Reports. https://doi.org/10.1038/s41598-024-60210-7  
14. Nazir, H., et al. (2025). *Leveraging Multilingual Transformer for Multiclass Sentiment Analysis in Code-Mixed Data of Low-Resource Languages*. IEEE Access. https://doi.org/10.1109/access.2025.3527710  
15. Yang, Y., et al. (2025). *Short-Text Sentiment Classification Model Based on BERT and Dual-Stream Transformer Gated Attention Mechanism*. Electronics. https://doi.org/10.3390/electronics14193904  
16. Das, R., et al. (2025). *Enhancing sentiment analysis accuracy on social media comments using a tuned BERT model*. Discover Computing. https://doi.org/10.1007/s10791-025-09599-x  
17. Alfinsyah, M. A., et al. (2025). *Evaluating the Impact of Random Over Sampling on IndoBERT Performance for Indonesian Sentiment Analysis*. Journal of Applied Informatics and Computing. https://doi.org/10.30871/jaic.v9i6.11488  
18. Afuan, L., et al. (2025). *Optimizing BERT Models with Fine-Tuning for Indonesian Twitter Sentiment Analysis*. Journal of Wireless Mobile Networks, Ubiquitous Computing, and Dependable Applications. https://doi.org/10.58346/jowua.2025.i2.016  
19. Widyananda, W., et al. (2025). *Machine Learning and Transformer-based Model for Sentiment Analysis of Indonesian E-Commerce Reviews*. The Indonesian Journal of Computer Science. https://doi.org/10.33022/ijcs.v14i4.4980  
20. Adhim, M. A., et al. (2025). *Optimization of IndoBERT for Sentiment Analysis of FOMO on Social Media Through Fine-Tuning and Hybrid Labeling*. Journal of Applied Informatics and Computing. https://doi.org/10.30871/jaic.v9i6.11686  
