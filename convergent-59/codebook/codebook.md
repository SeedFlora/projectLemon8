# Codebook for the Human-Checked Test Labels

The labels in `data/human_labels.csv` were assigned with the categories, definitions, and rules on this page. The definitions come from the label map (`configs/lemon8_label_map.json`, version 2026-10-02-v1), and the instructions and workbook layout come from the workbook generator (`code/paper/lemon8_ieee_rewrite_2026_10_03/tools/make_labeling_sheets.py`). `categories.csv` holds the category table in machine-readable form.

## Categories

The annotator saw the ID, the Indonesian name, the English name, and the Indonesian definition of each category. The English definitions are those of Table 3 of the paper, followed by a translation of the notes that the Indonesian definitions of categories 1, 4, and 6 carry.

| ID | Indonesian name | English name | Definition shown to the annotator (Indonesian) | English definition |
|---|---|---|---|---|
| 0 | Resep dan memasak | Recipes and cooking | Mencari resep, menu, ide makanan, atau belajar memasak. | Finding recipes, menus, or food ideas, or learning to cook. |
| 1 | Lifestyle dan rekomendasi | Lifestyle and recommendations | Referensi skincare, makeup, fashion, kesehatan, dan rekomendasi produk; ulasan sering membahas beberapa tema sekaligus. | Skincare, make-up, fashion, and health references and product recommendations. Note: reviews often discuss several themes at once. |
| 2 | Akun dan login TikTok | TikTok account and login | Login, penautan TikTok, pemulihan, atau kehilangan akun. | Login, TikTok linking, recovery, or loss of an account. |
| 3 | Konten dan ide kreatif | Content and creative ideas | Isi konten, inspirasi, kreativitas, kualitas konten, dan kegiatan kreator. | Content, inspiration, creativity, content quality, and creator activity. |
| 4 | Penggunaan aplikasi dan komunitas | App use and community | Antarmuka, akses, posting, interaksi, pengalaman memakai aplikasi, dan komunitas. Cluster ini luas dan perlu ditelaah. | Interface, access, posting, interaction, app experience, and community. Note: this cluster is broad and needs scrutiny. |
| 5 | Edit foto dan video | Photo and video editing | Fitur penyuntingan foto/video dan alur mengunggah hasil edit. | Photo or video editing features and uploading edited results. |
| 6 | Analisis kulit dan wajah | Skin and face analysis | Pemeriksaan, scan, kondisi kulit, atau bentuk wajah; anggota tanpa istilah relevan masuk antrean review. | Skin or face checks and scans, skin condition, or face shape. Note: members without a relevant term go to the review queue. |
| 7 | Iklan dan promosi | Ads and promotion | Kehadiran iklan atau kesesuaian aplikasi dengan promosi. | Presence of ads, or whether the app matches its promotion. |
| X | Tidak ada / tidak jelas | None or unclear | Ulasan tidak membahas salah satu kategori di atas, atau maknanya tidak bisa ditentukan. | The review discusses none of the categories above, or its meaning cannot be determined. |

Each category merges topics of the 12-topic clustering teacher by meaning: category 0 joins topics 0 and 5, category 1 joins topics 1, 7, and 10, and category 3 joins topics 3 and 4, while categories 2, 4, 5, 6, and 7 are topics 2, 6, 8, 9, and 11. The pseudo-labels in `data/split_manifest.csv` and `data/test_predictions.csv` use the same IDs 0 to 7.

## Labeling Rules

1. Each review receives one label: the category 0 to 7 that names the service or feature the review discusses most.
2. A review that discusses several themes takes its dominant category, and the other themes go into the notes column.
3. X marks a review that discusses none of the eight categories or whose meaning cannot be determined. X reviews are excluded from scoring.
4. The label rests on the review text alone. The workbook shows no pseudo-label, model prediction, or probability.

## Workbook

The generator writes the workbook with two sheets.

- `Petunjuk` (instructions) lists six numbered instructions, the category table with the ID, Indonesian name, English name, and Indonesian definition, the X row, and a note naming the source file of the 324 test reviews.
- `Label` holds one row per test review with a running number, the review's `row_id`, the review text, a label cell restricted to 0 to 7 or X by a drop-down list, and a notes cell. The 324 reviews appear in one fixed random order (seed 2026). Row 2 shows one training review as a format example, labeled 0 and not scored (`row_id` 8826c8d82764a4c7ce80, from the original export).

The six instructions, as shown in Indonesian and translated into English:

| No. | Indonesian (as shown) | English |
|---|---|---|
| 1 | Buka sheet 'Label'. Untuk setiap ulasan, pilih SATU kategori 0-7 di kolom D (dropdown), yaitu layanan atau fitur yang paling dibahas ulasan itu. | Open the 'Label' sheet. For each review, choose ONE category 0-7 in column D (drop-down list), namely the service or feature the review discusses most. |
| 2 | Pilih X bila ulasan tidak membahas kategori mana pun di bawah, atau maknanya tidak bisa ditentukan. | Choose X when the review discusses none of the categories below, or its meaning cannot be determined. |
| 3 | Bila ulasan membahas beberapa tema, pilih yang paling dominan dan tulis tema lain di kolom E (Catatan). | When a review discusses several themes, choose the most dominant one and write the other themes in column E (Notes). |
| 4 | Kerjakan sendiri. Jangan melihat file pelabel lain, label otomatis, atau hasil model. | Work alone. Do not look at another labeler's file, the automatic labels, or model results. |
| 5 | Baris 2 di sheet 'Label' hanya CONTOH format (dari data training, tidak dinilai). Jangan diubah. | Row 2 of the 'Label' sheet is only a format EXAMPLE (from the training data, not scored). Do not change it. |
| 6 | Sel berwarna kuning adalah sel yang perlu diisi. Simpan file setelah selesai lalu kirim kembali. | Yellow cells are the cells to fill in. Save the file when finished and send it back. |

The generator writes two identical workbooks, A and B, which is why instruction 4 mentions another labeler's file. The next section describes how the two workbooks were used.

## Labeling Procedure

One annotator labeled all 324 test reviews in workbook A, the first pass. The same annotator then rechecked every label in a second pass, recorded in workbook B, and changed 10 labels. No second person labeled or checked the reviews, so the 96.9% agreement between the two passes does not estimate inter-annotator reliability.

The second-pass labels are the human-checked labels of the paper. Four reviews are X in both passes and are excluded, which leaves 320 scored reviews. `data/human_labels.csv` gives both passes as `first_pass_label` (workbook A) and `second_pass_label` (workbook B).

| First pass | Second pass | Reviews |
|---|---|---|
| 3 Content and creative ideas | 4 App use and community | 5 |
| 4 App use and community | 3 Content and creative ideas | 2 |
| 0 Recipes and cooking | 1 Lifestyle and recommendations | 1 |
| 1 Lifestyle and recommendations | 0 Recipes and cooking | 1 |
| 4 App use and community | 1 Lifestyle and recommendations | 1 |

Seven of the 10 changes lie between categories 3 and 4. Four changes moved the label toward the pseudo-label, five moved it away, and one moved it between two categories that both differ from the pseudo-label.

| Label | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | X |
|---|---|---|---|---|---|---|---|---|---|
| First pass | 44 | 79 | 41 | 84 | 38 | 20 | 7 | 7 | 4 |
| Second pass | 44 | 80 | 41 | 81 | 40 | 20 | 7 | 7 | 4 |

The workbooks are not released because they contain the review texts. The notes column is not released because its free text describes individual reviews.

## Examples

Two training texts per category from the original export (already public in this repository), taken as the confident texts with the highest teacher margin among those of 5 to 25 words. They show the teacher's category; the English glosses are the authors' translations.

| ID | Category | Review text | English gloss |
|---|---|---|---|
| 0 | Recipes and cooking | Wahh jadi smangat buat masak, luar biasa... | Wow, it makes me eager to cook, amazing... |
| 0 | Recipes and cooking | Sangat membantu saya😍 saya jadi bljar masak | Very helpful 😍 I am learning to cook |
| 1 | Lifestyle and recommendations | Bagus,banyak ngasih rekomendasi yg WOW | Good, it gives lots of WOW recommendations |
| 1 | Lifestyle and recommendations | Rekomendasi bgt ini mah banyak Champaign berhadiah🤩 | Highly recommended, lots of prize campaigns 🤩 |
| 2 | TikTok account and login | Sayang sekali, sekarang kalau mau login harus menggunakan akun tiktok. Padahal, tidak semua user mempunyai tiktok. Dan app ini termasuk app yg banyak membantu saya. | Too bad that logging in now requires a TikTok account, although not every user has TikTok; this app has helped me a lot. |
| 2 | TikTok account and login | Maaf yah klo harus login dgn akun tiktok saya hapus saja apk ini👎krn saya tidak ada akun tiktok dan tdk berniat unt dftar akun tiktok | Sorry, if I must log in with a TikTok account I will just delete this app 👎 because I have no TikTok account and do not intend to register one |
| 3 | Content and creative ideas | sangat diperkaya. lengkap dan kreatif | very enriching; complete and creative |
| 3 | Content and creative ideas | Lemon8 the best....ide kreatif sekali | Lemon8 the best... very creative ideas |
| 4 | App use and community | Sangat menyenangkan jika lau ada yang upload status baru..jadi tambah wawasan nya...terimakasih lemon8... | Very nice when someone uploads a new post... it broadens my knowledge... thank you Lemon8... |
| 4 | App use and community | Menginspirasi,menghibur,mudah digunakan, ada editing foto yg bagus & memudahkan untuk berkreasi, suka 💗 | Inspiring, entertaining, easy to use, with good photo editing that makes creating easy, love it 💗 (multi-topic: dominant theme is ease of use; editing is noted as another theme) |
| 5 | Photo and video editing | Bisa edit photo lebih keren dan bagus.. Jadi kesannya menarik ☺ | Photos can be edited to look cooler and better... so they look attractive ☺ |
| 5 | Photo and video editing | Bagus banget buat aku yang gak terlalu mahir edit photo | Great for me, as I am not very good at editing photos |
| 6 | Skin and face analysis | BAGUS BANGET BISA MNGECEK WAJAH KULIT AKU SUKA | VERY GOOD, IT CAN CHECK MY FACE AND SKIN, I LIKE IT |
| 6 | Skin and face analysis | Bermanfaat sekalii,bisa buat cek kondisi wajah terus bisa ngasih permasalahan kulit dan cara mengatasinya | Very useful: it checks the face condition and shows skin problems and how to treat them |
| 7 | Ads and promotion | Bagus bgt no iklan iklan | Really good, no ads |
| 7 | Ads and promotion | bagus apkny tanpa iklan banyak Sharingan | Good app without ads, lots of sharing |
