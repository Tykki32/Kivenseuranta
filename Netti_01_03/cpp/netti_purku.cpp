// ============================================================
// netti_purku.cpp - analyysin videon purku naytonohjaimella (VA-API) C++:lla (pybind11 + FFmpeg: libavformat, libavcodec, libavutil, libswscale).
//
// cv2.VideoCapture:n korvike niilta osin kuin netti_live.Lahde sita kayttaa (grab, retrieve, fps, ruutumaara): video puretaan naytonohjaimella (Intelin integroitu:
// i965- / iHD-ajuri; AMD: Mesa), ja prosessorille haetaan vain analyysiin otettavat ruudut (grab ilman retrieve ei siirra kuvaa). Haettu NV12-kuva muunnetaan BGR:ksi
// samoin kuin OpenCV (ja ffmpegin scale-suodin) sen tekee:
//   NV12 -> YUV 4:2:0 (vain varitasojen jarjestely, tarkka) -> libswscale YUV420P -> BGR24 (SWS_BICUBIC, ruudun omat varikerroimet ja -alue kuten ffmpeg 6.1:n vf_scale).
// H.264:n purku on standardin mukaan bittitarkka, joten tulos on tavu tavulta sama kuin cv2.VideoCapture:lla (tarkistus palvelimella: tools/testaa_gpu_purku.py).
// Prosessorilta saastyy videon purku (60 fps:n lahteessa kaksi ruutua analysoitua kohden); varimuunnos tehdaan edelleen prosessorilla.
//
// Lahde: tiedoston polku tai Python-virta, jolla on read(n) -> bytes (netti_live.PakattuVirta), kuten cv2.VideoCapture(virta, CAP_FFMPEG, ...).
// laite: VA-API-laite (/dev/dri/renderD128). Tyhja = purku prosessorilla: vain testaukseen (sama koodi ilman naytonohjainta; testi_nv12 kierrattaa kuvan NV12-muodon kautta).
//
// Kaannos Linuxissa (Ubuntu: libavformat-dev libavcodec-dev libavutil-dev libswscale-dev pkg-config):
//   g++ -O3 -std=c++17 -shared -fPIC $(python3 -m pybind11 --includes) $(pkg-config --cflags libavformat libavcodec libavutil libswscale) cpp/netti_purku.cpp
//       -o netti_purku$(python3 -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))") $(pkg-config --libs libavformat libavcodec libavutil libswscale)
// ============================================================
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/hwcontext.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>
#include <libavutil/pixdesc.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

std::string av_virhe(int r) {
    char b[AV_ERROR_MAX_STRING_SIZE] = {0};
    av_strerror(r, b, sizeof(b));
    return b;
}

double r2d(AVRational r) { return r.num == 0 || r.den == 0 ? 0.0 : double(r.num) / double(r.den); }

// ffmpeg 6.1 vf_scale.c parse_yuv_type(in_color_matrix = "auto", ruudun colorspace)
const int* varikertoimet(AVColorSpace cs) {
    int c = int(cs);
    if (c < 1 || c > 10 || c == 8) c = AVCOL_SPC_BT470BG;
    return sws_getCoefficients(c);
}

class Purkaja {
  public:
    Purkaja(py::object lahde, const std::string& laite, bool testi_nv12) : testi_nv12_(testi_nv12) {
        try {
            avaa(lahde, laite);
        } catch (...) {
            vapauta();
            throw;
        }
    }
    ~Purkaja() { vapauta(); }

    bool grab() {
        py::gil_scoped_release vapaa;
        std::lock_guard<std::mutex> lk(m_);
        if (suljettu_ || !ctx_) return false;
        if (valmiina_) {                       // avauksessa purettu ensimmainen ruutu
            valmiina_ = false;
            return true;
        }
        on_kuva_ = pura_seuraava();
        return on_kuva_;
    }

    // Viimeksi luetun ruudun aikaleima (s videon alusta) tai -1 (cv2.VideoCapture.get(CAP_PROP_POS_MSEC) / 1000).
    double aika_s() {
        std::lock_guard<std::mutex> lk(m_);
        if (suljettu_ || !on_kuva_ || !kuva_ || kuva_->best_effort_timestamp == AV_NOPTS_VALUE) return -1.0;
        AVStream* st = ic_->streams[vs_];
        const int64_t alku = st->start_time == AV_NOPTS_VALUE ? 0 : st->start_time;
        return double(kuva_->best_effort_timestamp - alku) * r2d(st->time_base);
    }

    // Viimeksi puretun ruudun BGR-kuva (korkeus, leveys, 3) tai None.
    py::object retrieve() {
        int w, h;
        {
            std::lock_guard<std::mutex> lk(m_);
            if (suljettu_ || !on_kuva_ || valmiina_) return py::none();
            w = kuva_->width;
            h = kuva_->height;
        }
        py::array_t<uint8_t> ulos({h, w, 3});
        uint8_t* p = ulos.mutable_data();
        bool ok;
        {
            py::gil_scoped_release vapaa;
            std::lock_guard<std::mutex> lk(m_);
            ok = !suljettu_ && on_kuva_ && kuva_->width == w && kuva_->height == h && muunna(p, w, h);
        }
        if (!ok) return py::none();
        return ulos;
    }

    void sulje() {
        suljettu_ = true;
        py::gil_scoped_release vapaa;
        std::unique_lock<std::mutex> lk(m_, std::try_to_lock);
        if (lk.owns_lock()) vapauta_lukittuna();      // muuten purkava saie on kesken: se lopettaa (suljettu_) ja tuhoaja vapauttaa
    }

    // cv2.VideoCapture.get(CAP_PROP_FPS) (OpenCV: CvCapture_FFMPEG::get_fps)
    double fps() const {
        if (!ic_ || vs_ < 0) return 0.0;
        AVStream* st = ic_->streams[vs_];
        double f = r2d(st->avg_frame_rate);
        if (f < 1e-6) f = r2d(av_guess_frame_rate(ic_, st, nullptr));
        if (f < 1e-6) f = 1.0 / r2d(st->time_base);
        return f;
    }

    // cv2.VideoCapture.get(CAP_PROP_FRAME_COUNT) (OpenCV: get_total_frames)
    double ruutuja() const {
        if (!ic_ || vs_ < 0) return 0.0;
        AVStream* st = ic_->streams[vs_];
        int64_t n = st->nb_frames;
        if (n == 0) {
            double s = double(ic_->duration) / double(AV_TIME_BASE);
            if (s < 1e-6) s = double(st->duration) * r2d(st->time_base);
            n = int64_t(std::floor(s * fps() + 0.5));
        }
        return double(n);
    }

    int leveys() const { return ctx_ ? ctx_->width : 0; }
    int korkeus() const { return ctx_ ? ctx_->height : 0; }
    bool gpu() const { return hwdev_ != nullptr; }
    std::string koodekki() const { return ctx_ && ctx_->codec ? ctx_->codec->name : ""; }
    std::string virhe() const { return virhe_; }
    long purkuvirheita() const { return purkuvirheet_; }

  private:
    // --- avaus ---
    void avaa(py::object lahde, const std::string& laite) {
        int r;
        if (py::isinstance<py::str>(lahde)) {
            std::string polku = lahde.cast<std::string>();
            py::gil_scoped_release vapaa;
            r = avformat_open_input(&ic_, polku.c_str(), nullptr, nullptr);
        } else {
            virta_ = lahde;
            const int koko = 1 << 16;
            avio_puskuri_ = static_cast<uint8_t*>(av_malloc(koko));
            avio_ = avio_alloc_context(avio_puskuri_, koko, 0, this, &Purkaja::lue_virrasta, nullptr, nullptr);
            if (!avio_) throw std::runtime_error("avio_alloc_context epaonnistui");
            avio_puskuri_ = nullptr;                    // avio omistaa (ja voi vaihtaa) puskurin
            ic_ = avformat_alloc_context();
            ic_->pb = avio_;
            ic_->flags |= AVFMT_FLAG_CUSTOM_IO;
            py::gil_scoped_release vapaa;                // lukukutsu ottaa GIL:n itse
            r = avformat_open_input(&ic_, nullptr, nullptr, nullptr);
        }
        if (r < 0) throw std::runtime_error("videon avaus epaonnistui: " + av_virhe(r) + lue_virhe_());
        {
            py::gil_scoped_release vapaa;
            r = avformat_find_stream_info(ic_, nullptr);
        }
        if (r < 0) throw std::runtime_error("videon tietojen luku epaonnistui: " + av_virhe(r));
        for (unsigned i = 0; i < ic_->nb_streams; i++) {
            if (ic_->streams[i]->codecpar->codec_type == AVMEDIA_TYPE_VIDEO) {
                vs_ = int(i);
                break;
            }
        }
        if (vs_ < 0) throw std::runtime_error("videossa ei ole kuvaa");
        AVCodecParameters* par = ic_->streams[vs_]->codecpar;
        const AVCodec* codec = avcodec_find_decoder(par->codec_id);
        if (!codec) throw std::runtime_error(std::string("purkajaa ei ole: ") + avcodec_get_name(par->codec_id));
        if (!laite.empty()) {
            for (int i = 0;; i++) {
                const AVCodecHWConfig* cfg = avcodec_get_hw_config(codec, i);
                if (!cfg) break;
                if ((cfg->methods & AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX) && cfg->device_type == AV_HWDEVICE_TYPE_VAAPI) {
                    hwfmt_ = cfg->pix_fmt;
                    break;
                }
            }
            if (hwfmt_ == AV_PIX_FMT_NONE) throw std::runtime_error(std::string("VA-API ei pura koodekkia ") + codec->name);
            r = av_hwdevice_ctx_create(&hwdev_, AV_HWDEVICE_TYPE_VAAPI, laite.c_str(), nullptr, 0);
            if (r < 0) {
                hwdev_ = nullptr;
                throw std::runtime_error("VA-API-laitetta " + laite + " ei voitu avata: " + av_virhe(r));
            }
        }
        ctx_ = avcodec_alloc_context3(codec);
        if (!ctx_) throw std::runtime_error("avcodec_alloc_context3 epaonnistui");
        r = avcodec_parameters_to_context(ctx_, par);
        if (r < 0) throw std::runtime_error("avcodec_parameters_to_context: " + av_virhe(r));
        ctx_->pkt_timebase = ic_->streams[vs_]->time_base;
        ctx_->thread_count = 1;
        if (hwdev_) {
            ctx_->hw_device_ctx = av_buffer_ref(hwdev_);
            ctx_->opaque = this;
            ctx_->get_format = &Purkaja::valitse_muoto;
        }
        r = avcodec_open2(ctx_, codec, nullptr);
        if (r < 0) throw std::runtime_error(std::string("purkajan ") + codec->name + " avaus epaonnistui: " + av_virhe(r));
        pkt_ = av_packet_alloc();
        kuva_ = av_frame_alloc();
        sw_ = av_frame_alloc();
        if (!pkt_ || !kuva_ || !sw_) throw std::runtime_error("muisti loppui");
        // Ensimmainen ruutu puretaan ja muunnetaan jo avauksessa: jos naytonohjain ei sita pura (profiili, ajuri), avaus epaonnistuu ja kutsuja kayttaa prosessoria.
        {
            py::gil_scoped_release vapaa;
            on_kuva_ = pura_seuraava();
        }
        if (!on_kuva_) throw std::runtime_error("ensimmaista ruutua ei saatu purettua" + (virhe_.empty() ? std::string() : ": " + virhe_) + lue_virhe_());
        if (hwdev_ && kuva_->format != hwfmt_) throw std::runtime_error("purkaja ei kayttanyt naytonohjainta");
        std::vector<uint8_t> testi(size_t(kuva_->width) * kuva_->height * 3);
        bool ok;
        {
            py::gil_scoped_release vapaa;
            ok = muunna(testi.data(), kuva_->width, kuva_->height);
        }
        if (!ok) throw std::runtime_error("ruudun muunnos BGR:ksi epaonnistui: " + virhe_);
        valmiina_ = true;
    }

    static AVPixelFormat valitse_muoto(AVCodecContext* c, const AVPixelFormat* muodot) {
        auto* self = static_cast<Purkaja*>(c->opaque);
        for (const AVPixelFormat* p = muodot; *p != AV_PIX_FMT_NONE; p++)
            if (*p == self->hwfmt_) return *p;
        self->virhe_ = "naytonohjain ei pura tata videota (profiili tai koko)";
        return AV_PIX_FMT_NONE;                        // ei hiljaista paluuta prosessoripurkuun
    }

    static int lue_virrasta(void* opaque, uint8_t* buf, int n) {
        auto* self = static_cast<Purkaja*>(opaque);
        if (self->suljettu_) return AVERROR_EOF;
        py::gil_scoped_acquire gil;
        try {
            py::object b = self->virta_.attr("read")(n);
            char* data = nullptr;
            Py_ssize_t len = 0;
            if (PyBytes_Check(b.ptr())) {
                if (PyBytes_AsStringAndSize(b.ptr(), &data, &len) < 0) throw py::error_already_set();
                if (len > n) len = n;
                if (len <= 0) return AVERROR_EOF;
                std::memcpy(buf, data, size_t(len));
                return int(len);
            }
            py::buffer_info bi = py::buffer(b).request();
            len = std::min<Py_ssize_t>(bi.size * bi.itemsize, n);
            if (len <= 0) return AVERROR_EOF;
            std::memcpy(buf, bi.ptr, size_t(len));
            return int(len);
        } catch (py::error_already_set& e) {
            self->lukuvirhe_ = e.what();
            return AVERROR(EIO);
        } catch (std::exception& e) {
            self->lukuvirhe_ = e.what();
            return AVERROR(EIO);
        }
    }

    std::string lue_virhe_() const { return lukuvirhe_.empty() ? std::string() : " (virran luku: " + lukuvirhe_ + ")"; }

    // --- purku: OpenCV:n CvCapture_FFMPEG::grabFrame (send/receive) ---
    bool pura_seuraava() {
        if (avcodec_receive_frame(ctx_, kuva_) >= 0) return true;
        size_t lukuyrityksia = 0, purkuyrityksia = 0;
        while (!suljettu_) {
            av_packet_unref(pkt_);
            int r = av_read_frame(ic_, pkt_);
            if (r == AVERROR(EAGAIN)) continue;
            bool loppu = r < 0;
            if (!loppu && pkt_->stream_index != vs_) {
                if (++lukuyrityksia > 4096) return false;
                continue;
            }
            if (avcodec_send_packet(ctx_, loppu ? nullptr : pkt_) < 0) return false;
            r = avcodec_receive_frame(ctx_, kuva_);
            if (r >= 0) return true;
            if (r == AVERROR(EAGAIN)) continue;
            purkuvirheet_++;
            if (++purkuyrityksia > 64) return false;
        }
        return false;
    }

    // --- muunnos BGR:ksi: NV12 -> YUV420P (tarkka) -> swscale BGR24 kuten ffmpeg 6.1:n scale-suodin ---
    bool muunna(uint8_t* ulos, int w, int h) {
        AVFrame* src = kuva_;
        const AVColorSpace varit = kuva_->colorspace;          // varikerroin ja -alue puretusta ruudusta (siirto kopioi vain kuvan)
        const AVColorRange alue = kuva_->color_range;
        if (kuva_->format == hwfmt_ && hwdev_) {
            if (sw_->buf[0] && (sw_->width != kuva_->width || sw_->height != kuva_->height)) av_frame_unref(sw_);
            int r = av_hwframe_transfer_data(sw_, kuva_, 0);    // ensimmainen kerta varaa NV12-puskurin, sen jalkeen sama puskuri kaytetaan uudelleen
            if (r < 0) {
                av_frame_unref(sw_);
                virhe_ = "ruudun haku naytonohjaimelta epaonnistui: " + av_virhe(r);
                return false;
            }
            src = sw_;
        }
        const uint8_t* tasot[4] = {nullptr, nullptr, nullptr, nullptr};
        int rivit[4] = {0, 0, 0, 0};
        AVPixelFormat muoto = AVPixelFormat(src->format);
        const int cw = (w + 1) / 2, ch = (h + 1) / 2;
        if (muoto == AV_PIX_FMT_YUV420P && testi_nv12_) {           // testi: sama NV12-polku kuin naytonohjaimelta
            nv12_.resize(size_t(cw) * 2 * ch);
            for (int y = 0; y < ch; y++) {
                const uint8_t* u = src->data[1] + size_t(y) * src->linesize[1];
                const uint8_t* v = src->data[2] + size_t(y) * src->linesize[2];
                uint8_t* d = nv12_.data() + size_t(y) * cw * 2;
                for (int x = 0; x < cw; x++) {
                    d[2 * x] = u[x];
                    d[2 * x + 1] = v[x];
                }
            }
            lomita_pois(nv12_.data(), cw * 2, cw, ch);
            tasot[0] = src->data[0];
            rivit[0] = src->linesize[0];
            tasot[1] = u_;
            tasot[2] = v_;
            rivit[1] = rivit[2] = uv_rivi_;
        } else if (muoto == AV_PIX_FMT_NV12) {
            lomita_pois(src->data[1], src->linesize[1], cw, ch);
            tasot[0] = src->data[0];
            rivit[0] = src->linesize[0];
            tasot[1] = u_;
            tasot[2] = v_;
            rivit[1] = rivit[2] = uv_rivi_;
            muoto = AV_PIX_FMT_YUV420P;
        } else if (muoto == AV_PIX_FMT_YUV420P || muoto == AV_PIX_FMT_YUVJ420P) {
            for (int i = 0; i < 3; i++) {
                tasot[i] = src->data[i];
                rivit[i] = src->linesize[i];
            }
        } else {
            const char* nimi = av_get_pix_fmt_name(muoto);
            virhe_ = std::string("ruudun muotoa ") + (nimi ? nimi : "?") + " ei tueta (vain 8-bittinen 4:2:0)";
            return false;
        }
        if (!sws_ || sws_w_ != w || sws_h_ != h || sws_muoto_ != muoto || sws_alue_ != alue) {
            if (sws_) sws_freeContext(sws_);
            sws_ = sws_alloc_context();
            if (!sws_) {
                virhe_ = "sws_alloc_context epaonnistui";
                return false;
            }
            av_opt_set_int(sws_, "sws_flags", SWS_BICUBIC, 0);
            av_opt_set_int(sws_, "threads", 1, 0);
            av_opt_set_int(sws_, "srcw", w, 0);
            av_opt_set_int(sws_, "srch", h, 0);
            av_opt_set_int(sws_, "src_format", muoto, 0);
            av_opt_set_int(sws_, "dstw", w, 0);
            av_opt_set_int(sws_, "dsth", h, 0);
            av_opt_set_int(sws_, "dst_format", AV_PIX_FMT_BGR24, 0);
            if (alue != AVCOL_RANGE_UNSPECIFIED) av_opt_set_int(sws_, "src_range", alue == AVCOL_RANGE_JPEG, 0);
            av_opt_set_int(sws_, "src_v_chr_pos", 128, 0);       // vf_scale: MPEG-kromasijainti 4:2:0-lahteelle
            int r = sws_init_context(sws_, nullptr, nullptr);
            if (r < 0) {
                sws_freeContext(sws_);
                sws_ = nullptr;
                virhe_ = "sws_init_context: " + av_virhe(r);
                return false;
            }
            sws_w_ = w;
            sws_h_ = h;
            sws_muoto_ = muoto;
            sws_alue_ = alue;
        }
        {   // vf_scale.c scale_frame: kertoimet ja alue ruudusta joka kerta
            int *inv, *tab, in_full, out_full, kirkkaus, kontrasti, kyllaisyys;
            sws_getColorspaceDetails(sws_, &inv, &in_full, &tab, &out_full, &kirkkaus, &kontrasti, &kyllaisyys);
            const int* k = varikertoimet(varit);
            if (alue != AVCOL_RANGE_UNSPECIFIED) in_full = alue == AVCOL_RANGE_JPEG;
            sws_setColorspaceDetails(sws_, k, in_full, k, out_full, kirkkaus, kontrasti, kyllaisyys);
        }
        uint8_t* kohde[4] = {ulos, nullptr, nullptr, nullptr};
        int kohde_rivi[4] = {w * 3, 0, 0, 0};
        if (w % 16 != 0) {                             // SIMD-muunnos voi kirjoittaa rivin yli: tasattu valipuskuri
            bgr_rivi_ = FFALIGN(w * 3, 64);
            bgr_.resize(size_t(bgr_rivi_) * (h + 1));
            kohde[0] = bgr_.data();
            kohde_rivi[0] = bgr_rivi_;
        }
        int r = sws_scale(sws_, tasot, rivit, 0, h, kohde, kohde_rivi);
        if (r != h) {
            virhe_ = "sws_scale palautti " + std::to_string(r) + " rivia";
            return false;
        }
        if (kohde[0] != ulos)
            for (int y = 0; y < h; y++) std::memcpy(ulos + size_t(y) * w * 3, bgr_.data() + size_t(y) * bgr_rivi_, size_t(w) * 3);
        return true;
    }

    // NV12:n lomitettu UV-taso -> erilliset U- ja V-tasot (u_, v_; rivin pituus uv_rivi_)
    void lomita_pois(const uint8_t* uv, int rivi, int cw, int ch) {
        int tarve = FFALIGN(cw, 64);
        if (!u_ || uv_rivi_ != tarve || uv_ch_ < ch) {
            av_freep(&u_);
            av_freep(&v_);
            uv_rivi_ = tarve;
            uv_ch_ = ch;
            u_ = static_cast<uint8_t*>(av_malloc(size_t(uv_rivi_) * (ch + 1)));
            v_ = static_cast<uint8_t*>(av_malloc(size_t(uv_rivi_) * (ch + 1)));
        }
        for (int y = 0; y < ch; y++) {
            const uint8_t* s = uv + size_t(y) * rivi;
            uint8_t* u = u_ + size_t(y) * uv_rivi_;
            uint8_t* v = v_ + size_t(y) * uv_rivi_;
            for (int x = 0; x < cw; x++) {
                u[x] = s[2 * x];
                v[x] = s[2 * x + 1];
            }
        }
    }

    void vapauta_lukittuna() {
        if (sws_) sws_freeContext(sws_);
        sws_ = nullptr;
        av_freep(&u_);
        av_freep(&v_);
        if (kuva_) av_frame_free(&kuva_);
        if (sw_) av_frame_free(&sw_);
        if (pkt_) av_packet_free(&pkt_);
        if (ctx_) avcodec_free_context(&ctx_);
        if (hwdev_) av_buffer_unref(&hwdev_);
        if (ic_) avformat_close_input(&ic_);         // AVFMT_FLAG_CUSTOM_IO: avio vapautetaan alla
        if (avio_) {
            av_freep(&avio_->buffer);
            avio_context_free(&avio_);
        }
        if (avio_puskuri_) av_freep(&avio_puskuri_);
        on_kuva_ = valmiina_ = false;
    }

    void vapauta() {
        std::lock_guard<std::mutex> lk(m_);
        vapauta_lukittuna();
    }

    AVFormatContext* ic_ = nullptr;
    AVIOContext* avio_ = nullptr;
    uint8_t* avio_puskuri_ = nullptr;
    py::object virta_;
    int vs_ = -1;
    AVCodecContext* ctx_ = nullptr;
    AVBufferRef* hwdev_ = nullptr;
    AVPixelFormat hwfmt_ = AV_PIX_FMT_NONE;
    AVPacket* pkt_ = nullptr;
    AVFrame* kuva_ = nullptr;
    AVFrame* sw_ = nullptr;
    SwsContext* sws_ = nullptr;
    int sws_w_ = 0, sws_h_ = 0;
    AVPixelFormat sws_muoto_ = AV_PIX_FMT_NONE;
    AVColorRange sws_alue_ = AVCOL_RANGE_UNSPECIFIED;
    uint8_t* u_ = nullptr;
    uint8_t* v_ = nullptr;
    int uv_rivi_ = 0, uv_ch_ = 0;
    std::vector<uint8_t> nv12_, bgr_;
    int bgr_rivi_ = 0;
    bool testi_nv12_ = false;
    bool on_kuva_ = false, valmiina_ = false;
    long purkuvirheet_ = 0;
    std::atomic<bool> suljettu_{false};
    std::mutex m_;
    std::string virhe_, lukuvirhe_;
};

}  // namespace

PYBIND11_MODULE(netti_purku, m) {
    m.doc() = "Analyysin videon purku naytonohjaimella (VA-API): cv2.VideoCapture-yhteensopiva grab / retrieve, BGR tavu tavulta kuten OpenCV";
    // FFmpegin omat ilmoitukset pois kuten OpenCV:ssa (esim. live-virran purkuvirheet); NETTI_PURKU_LOKI=1 nayttaa ne (vianetsinta: VA-API:n avaus)
    const char* loki = std::getenv("NETTI_PURKU_LOKI");
    av_log_set_level(loki && *loki && *loki != '0' ? AV_LOG_VERBOSE : AV_LOG_FATAL);
    m.def("versio", []() {
        return std::string("netti_purku 1 (libavcodec ") + AV_STRINGIFY(LIBAVCODEC_VERSION) + ", libswscale " + AV_STRINGIFY(LIBSWSCALE_VERSION) + ")";
    });
    py::class_<Purkaja>(m, "Purkaja")
        .def(py::init<py::object, const std::string&, bool>(), py::arg("lahde"), py::arg("laite"), py::arg("testi_nv12") = false)
        .def("grab", &Purkaja::grab)
        .def("retrieve", &Purkaja::retrieve)
        .def("sulje", &Purkaja::sulje)
        .def_property_readonly("fps", &Purkaja::fps)
        .def_property_readonly("aika_s", &Purkaja::aika_s)
        .def_property_readonly("ruutuja", &Purkaja::ruutuja)
        .def_property_readonly("leveys", &Purkaja::leveys)
        .def_property_readonly("korkeus", &Purkaja::korkeus)
        .def_property_readonly("gpu", &Purkaja::gpu)
        .def_property_readonly("koodekki", &Purkaja::koodekki)
        .def_property_readonly("virhe", &Purkaja::virhe)
        .def_property_readonly("purkuvirheita", &Purkaja::purkuvirheita);
}
