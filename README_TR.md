# TurboQuant+ // LLMTuning
### 2026 Yerel LLM Çıkarımı İçin Ekstrem Verimlilik Motoru

> **TurboQuant+** [[1]](https://github.com/TheTom/turboquant_plus) ve **LLMTuning** iki bağımsız ama tamamlayıcı teknolojidir. TurboQuant+ KV önbelleğini sıkıştırır, her token daha az bellek kullanır. LLMTuning model ağırlıklarını sanallaştırır, fiziksel RAM'den büyük katmanlar bile çalışabilir. Her ikisini ayrı ayrı ya da birlikte kullanabilirsiniz.

[Mimari Harita](MAP.md) | [Bellek / RSS Hedefleri](docs/memory-rss-targets.md) | [Yol Haritası](PLAN.md) | [English Guide](README.md)

---

## İki Teknoloji — ve Neden Farklılar

| | TurboQuant+ | LLMTuning |
|---|---|---|
| **Ne sıkıştırır** | KV önbelleği (dikkat anahtarları ve değerleri) | Model ağırlıkları (transformer katmanları) |
| **Nasıl** | Walsh-Hadamard rotasyonu + skaler kuantizasyon (2/3/4-bit) | `madvise(DONTNEED/WILLNEED)` — işletim sistemi sayfa tahliyesi |
| **Ne zaman yardımcı olur** | Uzun bağlam, büyük batch, VRAM taşması | Fiziksel RAM'den büyük modeller |
| **Diğeri olmadan çalışır mı?** | Evet — sadece `--cache-type-k turbo4 --cache-type-v turbo4` ekleyin | Evet — herhangi bir llama.cpp modeliyle çalışır |
| **Otomatik etkinleştirme** | Turbo önbellek türleri seçildiğinde her zaman aktif | Turbo önbellek türleri `turbo_async=true` tetiklediğinde otomatik aktif |
| **Çalışma maliyeti** | Her K/V yazımında CPU WHT rotasyonu; dikkat doğruluğu kaybı neredeyse sıfır | Arka plan I/O iş parçacığı; küçük önceden yükleme gecikmesi |

---

## Direk 1: TurboQuant+ (KV Önbellek Sıkıştırma)

![TurboQuant+ KV Önbellek Sıkıştırma Algoritması (PolarQuant + WHT)](docs/diagrams/turboquant_algorithm.png)

TurboQuant+, ICLR 2026 makalesinden (arXiv 2504.19874) PolarQuant algoritmasını [[2]](https://arxiv.org/abs/2504.19874) uygular. KV önbellek belleğini 2,5× ile 6,4× arasında neredeyse kayıpsız kaliteyle azaltır.

### Nasıl çalışır — adım adım

**1. Walsh-Hadamard Dönüşümü (WHT)**

Kuantize etmeden önce her K veya V vektörü rastgele bir Hadamard matrisiyle döndürülür. Bu, enerjiyi tüm boyutlara eşit olarak dağıtır, dağılımı yaklaşık Gaussian (Beta dağılımı) yapar. Gaussian dağılımlar, ham, sivri transformer aktivasyonlarından çok daha iyi kuantize edilir.

- WHT O(d log d) karmaşıklığındadır — büyük kafa boyutları için bile hızlı
- Aynı rotasyon her katmanda sabit bir rastgele tohum ile uygulanır

**2. 2, 3 veya 4 Bit Skaler Kuantizasyon (turbo2 / turbo3 / turbo4)**

Rotasyondan sonra her eleman bir merkeznoktaya eşlenir. Üç tür desteklenir:

| Tür | Bit | f16'ya göre sıkıştırma | WHT depolama alanı | Kullanım durumu |
|---|---|---|---|---|
| `turbo2` | 2 | ~6,4× | WHT-döndürülmüş | Maksimum RAM tasarrufu |
| `turbo3` | 3 | ~4,9× | WHT-döndürülmüş | Dengeli |
| `turbo4` | 4 | ~3,76× | **Doğal alan** | En iyi kalite, varsayılan |

> **Önemli — turbo4 alan farkı & QSA indexer koruması**: turbo2 ve turbo3, K/V'yi WHT-döndürülmüş alanda depolar. turbo4, K/V'yi **doğal (döndürülmemiş) alanda** depolar. Bu şu anlama gelir:
> - turbo2/turbo3 K için: Q@K^T hesaplamadan önce Q'nun da WHT-döndürülmüş olması gerekir
> - turbo4 K için: Q doğal alanda kalmalıdır
> - **Qwen4-35B-A3B** gibi hibrit QSA sparse-attention modellerinde `llama-memory-hybrid-idx.cpp`, küçük indexer önbelleğini rotasyonsuz (`q8_0`) tutarak ana KV `turbo4/turbo3` iken uzun prompt'larda **%100 birebir iğne hatırlama** sağlar.
> `llama-graph.cpp` grafik kodu bunu her katman için otomatik olarak yönetir.

**3. Metal GPU Çekirdekleri**

Apple Silicon'da, Flash Attention sırasında dequantizasyon Metal shader'ları içinde gerçekleşir. Vektörize olmayan FA yolu, turbo türleri için her zaman kullanılır (K≠V türü veya V herhangi bir turbo türü olduğunda vektörize yol devre dışı bırakılır). Çekirdekler: `kernel_flash_attn_ext_kturbo4_vturbo4`, `kernel_flash_attn_ext_kturbo4_vturbo2`, vb.

**4. CPU kuantizasyon yolu**

`ggml-turbo-quant.c` bir CPU yedek yolu sağlar. Kuantize etmeden önce `turbo_cpu_fwht()` uygular. CPU dequantize fonksiyonları döndürülmüş alanda kalır — ters WHT, çekirdek başına değil grafik seviyesinde uygulanır.

### TurboQuant+'ı tek başına çalıştırma (LLMTuning olmadan)

```bash
cd llama-cpp-turboquant
./build/bin/llama-cli \
    -m "../models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" \
    -ngl 99 \
    -c 4096 \
    --cache-type-k turbo4 \
    --cache-type-v turbo4 \
    -cnv -sys "Yardımcı bir asistansın."
```

Bu, en basit ve en kararlı yapılandırmadır. LLMTuning gerekmez. Model, her zamanki gibi VRAM/RAM'e sığmalıdır — yalnızca KV önbelleği sıkıştırılır.

Asimetrik sıkıştırma için (daha yüksek K kalitesi, daha fazla V tasarrufu):

```bash
--cache-type-k turbo4 --cache-type-v turbo2
```

---

## Direk 2: LLMTuning (Bellek Sanallaştırma)

![LLMTuning 3 Aşamalı Asenkron Ağırlık Sayfalama ve Bellek Hiyerarşisi](docs/diagrams/llmtuning_pipeline.png)

LLMTuning, LLM'niz için bir "işletim sistemi" görevi görür. Fiziksel RAM'i, SSD'de depolanan model ağırlıkları üzerinde kayan bir pencere olarak yönetir. Sonuç: 5GB'lık bir model, kararlı durumda 2GB'dan az fiziksel RAM ile çalışabilir.

### Nasıl çalışır — adım adım

**1. Soğuk Başlatma Tahliyesi**

Başlangıçta, model sanal belleğe mmap'lendikten sonra, LLMTuning hemen tüm transformer katman ağırlık sayfalarında `madvise(MADV_DONTNEED)` çağırır. Çekirdek bu fiziksel sayfaları serbest bırakır. Sanal adresler geçerli kalır — sayfalar isteğe göre diskten (veya mmap dosyasından) yeniden yüklenir.

**2. Tahminsel Sayfalama (WILLNEED)**

Her katman çalıştırılmadan önce, LLMTuning *sonraki* katmanın bellek bölgesinde `madvise(MADV_WILLNEED)` çağırır. İşletim sistemi, I/O ile GPU hesaplamayı örtüştürerek arka planda bu sayfaları SSD'den sayfa önbelleğine getirmeye başlar.

**3. Aktif Parçalama (DONTNEED)**

GPU bir katmanı bitirdikten hemen sonra, LLMTuning o katmanın ağırlıkları üzerinde `madvise(MADV_DONTNEED)` çağırır. Fiziksel RAM geri alınır. Herhangi bir anda yalnızca aktif katman + önceden yükleme tamponu fiziksel belleği işgal eder.

**4. Yerel Bütçe Keşfi**

LLMTuning, güvenli çalışma kümesi boyutunu belirlemek için `hw.memsize` (macOS) veya `/proc/meminfo` (Linux) okur. Demo betikleri bu bütçeden en uygun `-ngl` (GPU katmanları) ve batch boyutlarını hesaplar — `turboquant/cli_config_export.py` aracılığıyla `tq_cli_config.json`'a aktarılır.

### Otomatik Etkinleştirme, MoE/SSM Desteği & `--no-turbo-async`

LLMTuning, herhangi bir turbo önbellek türü kullanıldığında otomatik olarak etkinleşir (`--cache-type-k turbo*` veya `--cache-type-v turbo*` parametreleri `turbo_async=true` üzerinden 3 aşamalı hattı tetikler). Yoğun katmanlara ek olarak **MoE/SSM uzman tensörlerini** (`ffn_gate_exps`, `ffn_down_exps`, `ffn_up_exps`, `ffn_*_shexp`, `ssm_in`/`ssm_out`) ve `CPU_REPACK` / kısmi-offload ana bellek tamponlarını da kapsar.

Başlangıçta LLMTuning ayrıca **TQR (TurboQuant Repack)** önbellek dosyalarını yönetir. İlk çalıştırmada, sayfa hizalı yeniden paketlenmiş ağırlıkları `.tqr` dosyasına kaydeder. Sonraki çalıştırmalarda, sıfır tahsisli başlatma için bu dosyadan anında yükleme yapar. Farklı modellere ait eski TQR dosyaları otomatik olarak temizlenir.

- **Canlı doğrulama (16 GB Apple M4, `Qwen4-35B-A3B UD-IQ2_XXS`, diskte ~22 GB, `-ngl 0`, `--turbo-async`, `turbo4/turbo3`):** Soğuk Başlatma 41 katmanı tahliye edip TQR (`Pulse Sharding 2.5`) oluşturur; **~1,93 GB tepe RAM**, **0 swap**, **25,6 tok/s prefill** ve **16,2 tok/s decode** ile CPU üzerinde kararlı üretim yapar.
- **RAM'e sığan GPU modelleri için (`--no-turbo-async`):** Model zaten birleşik belleğe/VRAM'e sığıyorsa (ör. 16 GB MoE modellerde `-ngl 99`), SSD sayfalama olmadan tam hızda KV sıkıştırması almak için `--no-turbo-async` ekleyin.

### LLMTuning ile çalıştırma (demo betikleri)

```bash
# macOS
./run_turboquant_demo_macos.sh

# Linux
./run_turboquant_demo_linux.sh

# Windows
run_turboquant_demo.bat
```

Demo betikleri:
1. C++ motorunu Metal/CUDA/CPU bayraklarıyla derler
2. Model seçim menüsü sunar (Llama 3.1 8B, Qwen 2.5 32B, Command R+ 104B, GPT 20B, Gemma 4 31B, Qwen 2.5 Coder 7B, vb.)
3. Seçilen model yoksa indirir
4. LLMTuning doğrulama geçişi yapar (hattı doğrulamak için hızlı 50 token üretimi)
5. `llama-cli` ile ana interaktif oturumu başlatır

Windows'ta betik ek olarak `python -m turboquant.cli_config_export` çağırarak bellek katmanına duyarlı parametrelerle (ctx_len, önbellek türleri, batch boyutları, NGL) `tq_cli_config.json` oluşturur.

### Yalnızca TurboQuant+ ile TurboQuant+ + LLMTuning karşılaştırması

| Senaryo | Gereken RAM | Ne zaman kullanılır |
|---|---|---|
| Yalnızca TurboQuant+ | Tam model ağırlıkları + sıkıştırılmış KV | Model VRAM/RAM'e sığıyor; KV tasarrufu istiyorsunuz |
| TurboQuant+ + LLMTuning | ~1–2 aktif katman + önceden yükleme + sıkıştırılmış KV | Model fiziksel RAM'den büyük |
| Yalnızca LLMTuning (f16 KV) | ~1–2 aktif katman + tam f16 KV | Model çok büyük ama bağlam kısa |

**Somut örnek — 16GB MacBook'ta Llama 3.1 8B:**

| Yapılandırma | VRAM | Tepe RSS |
|---|---|---|
| Standart llama.cpp (f16 KV, tüm katmanlar) | 5 GB ağırlık + 2 GB KV | ~7–8 GB |
| Yalnızca TurboQuant+ (turbo4/turbo4, tüm katmanlar) | 5 GB ağırlık + ~0,5 GB KV | ~5,5 GB |
| TurboQuant+ + LLMTuning (Ultra-Eco) | ~1 GB aktif + ~0,5 GB KV | ~1,5 GB tepe RSS |

---

## Hızlı Başlangıç

### Gereksinimler
- **macOS**: Xcode Komut Satırı Araçları, Python 3.10+, Homebrew (`brew install libomp`)
- **Linux**: GCC/Clang, CMake 3.21+, OpenMP
- **Windows**: MSVC 2022, CMake

### Derleme

```bash
cd llama-cpp-turboquant

# macOS (Metal + OpenMP)
cmake -B build -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-cli

# Linux CUDA
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-cli
```

### Çalıştırma

```bash
# En basit — yalnızca TurboQuant+
./build/bin/llama-cli -m "../models/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" -ngl 99 -c 512 --cache-type-k turbo4 --cache-type-v turbo3 -sys "Sen yardımcı bir asistansın. Her zaman Türkçe ve teknik detay vererek cevap ver." -p "Hello! What is 2+2?" -n 50 --no-display-prompt

# LLMTuning ile tam demo
cd ..
./run_turboquant_demo_macos.sh
```

---

## Desteklenen Modeller

Demo betikleri ve güncel **`llama.cpp` `b13494`** tabanı aşağıdaki modeller için destek sunar:

| Model | Boyut | GGUF Quant | Notlar |
|---|---|---|---|
| **Qwen4-35B-A3B** | ~22 GB (Engram lazy-load) | UD-IQ2_XXS | `qwen4exp` + `--lazy-mode` + `draft-mtp` + QSA; **16 GB M4'te 196K context** (`turbo4/turbo3`, `--no-turbo-async`, 12.7 GB RSS, 264 tok/s prefill @ 11K, 39.7 tok/s decode, %100 iğne hatırlama) |
| **Inkling-2-Mini-Uncensored** | ~8.7 GB | AD-IQ2_M | `inkling2_loop` (26.4B MoE / 3.4B aktif); 16 GB'ta 256K+ context |
| **Muse-Glimmer-1.5-30B-Uncensored** | ~9.9 GB | IQ2_M | `muse-glimmer` (30B dense, 2 KV head); `turbo4/turbo2` ile 512K–1M bandı |
| Llama 3.1 8B Instruct | ~5 GB | Q4_K_M | Varsayılan seçim |
| Qwen 2.5 32B Instruct | ~20 GB | Q4_K_M | 32GB+ RAM gerekli |
| Command R+ 104B | ~43 GB | Q2_K | Ekstra — 64GB+ gerekli |
| Qwen 2.5 0.5B Instruct | ~400 MB | Q4_K_M | Hızlı test |
| GPT 20B (OpenAI OSS) | ~12 GB | Q4_K_M | Sohbet şablonu yok |
| Gemma 4 31B (Google) | ~18 GB | Q4_K_M | Native `gemma4` |
| Qwen 2.5 Coder 7B | ~5 GB | Q4_K_M | Kod odaklı |

### Uzun Bağlam KV Ölçeklemesi (`turbo4/turbo3`)

| Model | Dikkat / KV Mimarisi | Doğal Bağlam | 1M Tahmini KV (`turbo4/turbo3`) | Notlar |
|---|---|---|---|---|
| **Qwen4-35B-A3B** | 10 tam dikkat + 30 recurrent (~63 MiB sabit) + `q8_0` QSA indexer | 1M (`1.048.576`) | ~7,3 GiB | **16 GB M4'te 196K canlı doğrulandı** (12,5–12,7 GB RSS); 24–32 GB'ta 1M belleğe sığar |
| **Inkling-2-Mini** | 20 SWA (1024) + 8 döngülü global KV yuvası | 1M (`1.048.576`) | ~7,0 GiB | `AD-IQ2_M` (8,7 GB) 24 GB RAM'de 1M için kâğıt üzerinde rahat |
| **Muse-Glimmer-1.5-30B** | 39 SWA (2048) + 13 global (2 KV head) | 1M (`1.048.576`) | ~3,0 GiB | En düşük KV maliyeti (16 GB'ta 512K kâğıt üzerinde sığar), yoğun 30B decode hızı |
| **Gemma 4 26B-A4B** | SWA (1024) + global K=V (`head_dim=512`) | **256K** (`262.144`) | Yok (256K sınırı) | Doğal eğitim sınırı 256K |

> **1M bağlam gerçeklik notu:** 24–32 GB bellekli makinelerde KV + ağırlık hesabı tutar ve `turbo4/turbo3` + Metal QSA `use_sparse` ile **128K'ya kadar %100 birebir iğne hatırlama canlı doğrulandı (`126.637` token @ `216,6 tok/s` prefill, `38,92 tok/s` decode, 16 GB M4)**. Ancak temel M4'te tam 1M prefill saatler sürer (prompt önbelleği kritik olur) ve 256K–1M RULER/iğne testleri ayrıca yapılmalıdır.

### Hazır Release Paketleri & `qwen4-mac` Entegrasyonu

İşletim sistemine özel derlenmiş `llama-server`, `llama-cli` ve `llama-bench` paketleri (`v1.2.0-b13494` itibarıyla) [GitHub Releases](https://github.com/alicangnll/turboquant_plus/releases) altında yayınlanır:
- `turboquant-llama-macos-arm64.tar.gz` (Apple Silicon Metal, gömülü shader'lar)
- `turboquant-llama-linux-x64.tar.gz` / `turboquant-llama-linux-arm64.tar.gz` (Linux CPU)
- `turboquant-llama-linux-x64-cuda.tar.gz` (Linux NVIDIA CUDA 12.8)
- `turboquant-llama-linux-x64-vulkan.tar.gz` (Linux Vulkan — AMD/Intel/NVIDIA)
- `turboquant-llama-windows-x64.zip` (Windows x64)

[`alicangnll/qwen4-mac`](https://github.com/alicangnll/qwen4-mac) içinde **TurboQuant+ varsayılan motordur** (`ENGINE=turboquant`). **Homebrew** (macOS Apple Silicon / Linuxbrew) veya `install.sh` / `install.ps1` ile tek komutla kurulur:

```bash
# Homebrew ile kurulum:
brew install alicangnll/tap/qwen4

# Kurulum ve günlük komutlar:
qwen4 engine turboquant            # OS'e uygun release paketini indirir + 160K–256K context açar
qwen4 upgrade                      # Hem qwen4 CLI'ı (brew) hem en son TurboQuant+ release'ini günceller
qwen4 context 160k                 # Bağlam boyutunu kalıcı değiştirir (64k / 128k / 160k / 196k / 256k / 1m)
qwen4 kv turbo4/turbo3             # KV önbellek kuantizasyonunu değiştirir
qwen4 llmtuning [status|on|off]    # 3 aşamalı LLMTuning SSD ağırlık sayfalamasını açar/kapatır
qwen4 engine default               # Standart llama-server'a geri döner
```

## Kilometre Taşları

- **Ultra-Eco Modu**: 16GB sistemlerde 8B modeller ~1,5GB tepe RSS ile çalışıyor
- **Yüksek Bağlam**: 128GB MacBook'ta 128K bağlamda 104B modeller
- **Düşük RAM Kararlılığı**: 24GB M2/M3 çiplerinde 70B modellerin kararlı çıkarımı

---

## Benchmark
![Apple M4 16 GB Canlı Ölçümler — TurboQuant+ & LLMTuning](benchmark/benchmark_m4_16gb_turboquant.png)

### Soğuk NVMe SSD Blok Okuma Gecikmesi (Apple M4 Mac mini, `F_NOCACHE`)

Apple M4 Mac mini (16 GB Birleşik Bellek, baz 256 GB NVMe SSD) üzerinde `fcntl(F_NOCACHE)` kullanılarak, OS sayfa önbelleği baypas edilip hiç okunmamış `11,62 GB` GGUF dosyasında çakışmayan rastgele ofsetlerle (QD=1) doğrudan ölçülmüştür. Sıralı soğuk NVMe okuma (512 MB): **2.129 – 2.349 MB/s**.

| Blok Boyutu | Ortalama Gecikme | p50 | p95 | Efektif Bant Genişliği |
|---|---:|---:|---:|---:|
| **4 KB** (tek sayfa / Engram fault) | 0,109 ms | 0,116 ms | 0,122 ms | 38 MB/s |
| **64 KB** | 0,134 ms | 0,136 ms | 0,157 ms | 489 MB/s |
| **256 KB** | 0,259 ms | 0,255 ms | 0,319 ms | 1.012 MB/s |
| **1 MB** (`1.024 KB`) | 0,742 ms | 0,741 ms | 0,834 ms | 1.413 MB/s |
| **4 MB** (`4.096 KB`) | 2,046 ms | 2,039 ms | 2,135 ms | 2.050 MB/s |
| **16 MB** (`16.384 KB`) | 7,143 ms | 7,108 ms | 7,528 ms | 2.349 MB/s |

### Soğuk KV Blok Geri Okuma (SSD) vs. Yeniden Prefill (`Qwen4-35B-A3B`, `turbo4/turbo3`)

`Qwen4-35B-A3B` (`qwen4exp`) 41 katmanda 10 tam dikkat (`2 KV head × 256 dim`) ve 31 sabit boyutlu DeltaNet/SSM katmanı içerir: `turbo4/turbo3` KV boyutu **4,84 KB/token** (`q8_0` QSA indexer dahil **~10,16 KB/token**). M4 üzerinde ölçülen prefill hızı: **~264 – 272 tok/s** (~3,7 ms/token).

| Blok Granülaritesi | KV Blok Boyutu (`turbo4/turbo3` — saf / indexer dahil) | Soğuk NVMe Okuma | Yeniden Prefill (~270 tok/s) | Kazanç (Geri Okuma vs. Yeniden Hesaplama) |
|---|---:|---:|---:|---:|
| **256 token** | 1,2 MB / 2,5 MB | ~0,9 – 1,5 ms | ~950 ms | **~600 – 1.000×** |
| **1.024 token** | 4,8 MB / 10,2 MB | ~2,4 – 4,8 ms | ~3.790 ms (~3,8 sn) | **~800 – 1.500×** |

> **Kritik mimari ayrım:** Soğuk SSD blok geri yükleme, prefix/oturum geri getirmede ve sparse top-K blok çekmede yeniden prefill'den 2–3 mertebe daha hızlıdır. Ancak *her decode adımında* GB'larca soğuk KV'yi ~2,3 GB/s SSD'den taramak üretim hızını darboğaza sokar; bu nedenle TurboQuant+ KV önbelleğini sıkıştırarak Birleşik Bellekte tutar (~1,6 GB @ 160K, ~10 GB @ 1M), SSD I/O ise Engram (`--lazy-mode`) ve soğuk blok/prefix geri yükleme senaryolarında kullanılır.

![8B Baseline Benchmark Sonuçları](benchmark/benchmark_results_8b.png)

### Dense Model KV Matrisi (Apple M4 16 GB, 16K bağlam, `fa on`)

İki dense modelde tam K/V önbellek-tipi matrisi (`llama-bench -p 16384 -n 64 -fa on`, build `31f0635`, 2 çalıştırma medyanı):

| K/V Yapılandırması | Bilge-9B prefill | Bilge-9B decode | Inkling-26B prefill | Inkling-26B decode | KV bellek |
|---|---:|---:|---:|---:|---|
| `f16 / f16` (referans) | 136,8 t/s | 19,2 t/s | 95,1 t/s | 17,1 t/s | 1,0x |
| **`f16 K / turbo4 V`** | **146,5 t/s (+%7)** | 17,5 t/s (-%9) | 93,0 t/s (-%2) | 15,6 t/s (-%9) | **~0,5x (V)** |
| `turbo4 K / f16 V` | 46,5 t/s (-%66) | 15,4 t/s (-%20) | 94,1 t/s (-%1) | 15,7 t/s (-%8) | ~0,5x (K) |
| `turbo4 K / turbo4 V` | 109,8 t/s (-%20) | 16,4 t/s (-%15) | 92,2 t/s (-%3) | 14,7 t/s (-%14) | ~0,25x |

![Dense Model KV Matrisi Apple M4](benchmark/benchmark_dense_kv_matrix_m4.png)

**Dense modeller için bulgular** (her iki model ölçüldü; decode ağırlık-bantgenişliği-sınırlı olduğundan KV sıkıştırma decode'u yalnız hafif etkiler):

- **Önerilen dense yapılandırması: `--cache-type-k f16 --cache-type-v turbo4`.** Prefill f16 hızında (Bilge-9B'de üzerinde) kalır ve KV önbelleğinin V yarısı ~4x küçülür. Model sığıyor ama bağlam uzuncuysa bunu kullanın.
- **Dense modellerde K'ya asla turbo koymayın** — K tarafındaki rotasyon + kuantizasyon KQ çarpımını yavaşlatır ve qwen3 ailesi modellerde uzun bağlamda prefill'i çökertir (Bilge-9B: 136,8 -> 46,5 t/s). Inkling'in looped-core dikkat mimarisi tolere ediyor ama hiçbir kazanç yok.
- `turbo4/turbo4` **hibrit dikkat modelleri** içindir (QSA sparse indexer'lı Qwen4-35B-A3B); dense modellerde `f16/turbo4`'tan kesinlikle kötüdür.
- Kısa bağlamda (2K) tüm turbo yapılandırmaları ya başa baş ya da yavaştır — dense decode ağırlık bant genişliğine bağlıdır, KV trafiğine değil. Turbo-V kazancı, KV trafiğinin bant genişliği bütçesinde gerçek paya dönüştüğü uzun bağlamda ortaya çıkar.

## Benchmark Prompt

Farklı iş yüklerinde (özellikle MoE + MTP spekülatif çözümleme ile) gerçek dünya decode hızını tekrarlanabilir biçimde ölçmek için aşağıdaki 4 İngilizce prompt'u doğrudan kopyalayıp deneyebilirsiniz. Güvenilir kararlı `tok/s` ölçümü için **300–500+ token** üreten prompt'lara (1–3) odaklanın; 50–150 token'lık kısa yanıtlar ilk token gecikmesi ve düşünme→metin geçişinden fazla etkilenir.

### 1. Code Generation (Yüksek MTP Kabulü — Gerçek Üst Hız)
*Apple M4 16 GB beklentisi (`Qwen4-35B-A3B-UD-IQ2_XXS`, `KV=turbo4/turbo3`, `MTP max=2`): **40–46 tok/s** (~%75–90 MTP kabul)*

```text
Write a production-quality async Token Bucket + Sliding Window rate limiter class in Python using only the standard library (asyncio, collections, time, dataclasses). Include an in-memory Redis-like TTL cache, per-key rate limits, burst support, an async context manager (`async with limiter.acquire(key):`), and at least 6 thorough unit tests using `unittest.IsolatedAsyncioTestCase`. Output only clean, well-documented, complete code.
```

### 2. Structured JSON Generation (MTP Tavan Hızı)
*Apple M4 16 GB beklentisi: **44–52 tok/s** (~%85–95 MTP kabul — 120 GB/s bellek bant genişliğinin pratik tavanı)*

```text
Generate a valid JSON array of 25 products for an e-commerce REST API. Every product must contain the exact fields: `id` (formatted as `PRD-001`), `sku`, `name`, `category`, `price_usd`, `stock`, `rating`, `tags` (array of 3 strings), `dimensions_cm` (`width`, `height`, `depth`), and `is_active`. Output only valid JSON with no extra explanation.
```

### 3. Long-Form Technical Prose (Kararlı Doğal Dil Decode)
*Apple M4 16 GB beklentisi: **35–40 tok/s** (~%55–70 MTP kabul — 600+ token boyunca kararlı düzyazı hızı)*

```text
Write a comprehensive technical guide explaining KV cache compression, FlashAttention, Mixture-of-Experts (MoE) routing, and Multi-Token Prediction (MTP) in modern large language models. In each section, contrast memory-bandwidth-bound decode with compute-bound prefill, explain why these techniques are critical on 16 GB unified-memory Apple Silicon devices, and walk through long-context (128K+) bottlenecks with concrete numbers. Make it at least 800 words.
```

### 4. Compact Reasoning + Hardware Math (Dengeli Düşünme & Özet)
*Apple M4 16 GB beklentisi: **37–42 tok/s** (düşünme + yapısal özet dengesi)*

```text
When running a 35B-parameter (3B active) MoE model with a 163K context window on a 16 GB Apple M4 Mac mini:
1) Why is token generation speed governed by memory bandwidth (120 GB/s) rather than GPU TFLOPS?
2) Why does MTP speculative decoding yield +45% speedup on code generation but only +15% on free-form chat?
Answer both questions step by step using explicit formulas and numbers.
```

## Kaynakça

1. Turney, T. (2026). *TurboQuant+: Extreme-Efficiency Inference Engine for Large Language Models*. GitHub repository. [https://github.com/TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus)
2. *PolarQuant Algorithm*. ICLR 2026. (arXiv:2504.19874)

---

## Katkı

Bu proje `llama.cpp`'nin deneysel bir çatallamasıdır. Araştırma yol haritası için [PLAN.md](PLAN.md)'ye bakın.

**Lisans**: Apache 2.0. Telif Hakkı 2026 Tom Turney.
