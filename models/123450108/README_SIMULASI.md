# Dokumentasi Pengujian Simulasi Transformer



## 1. Tujuan



Pengujian simulasi dilakukan untuk memastikan model Transformer pada NIM 123450108 dapat dijalankan secara end-to-end, mulai dari pembentukan data, pelatihan, validasi, hingga prediksi pada data test.



Pengujian menggunakan data sintetis (dummy), bukan data hasil pengukuran sensor pompa. Pengujian ini bertujuan memeriksa fungsionalitas pipeline dan kesesuaian bentuk input-output model.



## 2. Struktur File



- `model.py`: implementasi arsitektur Transformer.

- `run.py`: runner eksperimen menggunakan dataset utama.

- `run_simulasi.py`: runner pengujian menggunakan data sintetis.

- `README_SIMULASI.md`: dokumentasi pengujian simulasi.



Hasil pengujian disimpan secara terpisah pada folder `results/123450108_simulasi/`.



## 3. Spesifikasi Data dan Model



Data sintetis terdiri dari tiga kelas dengan panjang sinyal 200 sampel per jendela.



| Dataset | Jumlah data | Bentuk |

|---|---:|---|

| Train | 108 | `(108, 1, 200)` |

| Validation | 36 | `(36, 1, 200)` |

| Test | 36 | `(36, 1, 200)` |



Bentuk input model adalah `[batch, 1, 200]`, sedangkan bentuk output logit adalah `[batch, 3]`, yang merepresentasikan tiga kelas.



## 4. Cara Menjalankan



Jalankan perintah berikut dari direktori utama repository:



```powershell

python .\models\123450108\run_simulasi.py

```



Runner akan membentuk data sintetis, membagi dataset, membangun model Transformer, melakukan pelatihan selama 30 epoch, serta menghasilkan prediksi untuk data validasi dan test.



## 5. Hasil Pengujian



| Metrik | Hasil |

|---|---:|

| Validation Accuracy | 1.000 |

| Validation Macro-F1 | 1.000 |

| Test Accuracy | 1.000 |

| Test Macro-F1 | 1.000 |

| Epoch terbaik | 2 |

| Jumlah parameter | 85.123 |

| Durasi | 1,45 detik |



Hasil tersebut diperoleh dari data sintetis yang memiliki pola antarkelas yang dibuat berbeda. Oleh karena itu, hasil ini tidak merepresentasikan performa model pada data sensor pompa asli.



## 6. Artefak Pengujian



Hasil pengujian disimpan dalam folder `results/123450108_simulasi/`, meliputi:



- `hasil_simulasi.json`

- `pred_val.npy`

- `pred_test.npy`



## 7. Kesimpulan



Model Transformer berhasil menjalankan proses pelatihan, validasi, dan prediksi pada data sintetis tanpa error. Bentuk input model adalah `[batch, 1, 200]` dan bentuk output adalah `[batch, 3]`.



Pengujian ini membuktikan bahwa runner dan pipeline model dapat berjalan secara teknis, bukan membuktikan kemampuan generalisasi model pada data sensor asli.



