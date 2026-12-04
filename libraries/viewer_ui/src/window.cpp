#include <renderer/viewer_ui/window.hpp>

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>
#include <GLFW/glfw3.h>

#include "platform/window_theme.hpp"

#if defined(_WIN32)
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <thread>

namespace renderer::viewer_ui
{

namespace 
{
// レンダラは複数スレッドで動かす．
// 複数のスレッドからアクセスしたときにアトミック操作する
std::atomic_bool window_active{false};

void report_glfw_error(int code, const char* message) noexcept
{
    std::fprintf(stderr, "[GLFW %d] %s\n", code, message ? message : "unknown error");
}

// GLFW の戻り値だけではエラー名の内容が分かりにくいので，その診断結果を例外メッセージに含める
std::string glfw_failure(const char* operation)
{
    const char* description = nullptr;
    const int code = glfwGetError(&description);
    return std::string(operation) + " failed (" + std::to_string(code) + "): "
        + (description ? description : "no GLFW diagnostic");
}

ImFont* add_first_available_font(
    ImFontAtlas& atlas,
    std::span<const std::filesystem::path> paths,
    bool merge)
{
    ImFontConfig config;
    config.Flags |= ImFontFlags_NoLoadError;
    config.MergeMode = merge;
    for (const auto& path : paths)
    {
        const auto utf8 = path.u8string();
        if (ImFont* font = atlas.AddFontFromFileTTF(
            reinterpret_cast<const char*>(utf8.c_str()), 0.0f, &config))
        {
            return font;
        }
    }
    return nullptr;
}

void configure_viewer_fonts(ImGuiIO& io)
{
#if defined(_WIN32)
    std::array<wchar_t, MAX_PATH> windows_directory{};
    const auto length = GetWindowsDirectoryW(
        windows_directory.data(), static_cast<UINT>(windows_directory.size()));
    if (length == 0 || length >= windows_directory.size())
    {
        io.FontDefault = io.Fonts->AddFontDefault();
        return;
    }
    const auto directory = std::filesystem::path(windows_directory.data()) / "Fonts";
    const std::array primary{directory / "segoeui.ttf"};
    const std::array japanese{directory / "meiryo.ttc", directory / "YuGothR.ttc"};
#elif defined(__APPLE__)
    const std::array primary{
        std::filesystem::path("/System/Library/Fonts/Helvetica.ttc")};
    const std::array japanese{
        std::filesystem::path(u8"/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc")};
#else
    const std::array primary{
        std::filesystem::path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        std::filesystem::path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf")};
    const std::array japanese{
        std::filesystem::path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        std::filesystem::path("/usr/share/fonts/truetype/noto/NotoSansJP-Regular.ttf"),
        std::filesystem::path("/usr/share/fonts/truetype/ipafont-gothic/ipag.ttf")};
#endif

    io.FontDefault = add_first_available_font(*io.Fonts, primary, false);
    if (!io.FontDefault) io.FontDefault = io.Fonts->AddFontDefault();

    // ImGui 1.92 以降は，基本フォントにない文字を追加フォントから必要時に読み込む．
    // 日本語フォントが未導入でも起動を続けるが，その環境では日本語の表示を保証しない．
    static_cast<void>(add_first_available_font(*io.Fonts, japanese, true));
}

// 24-bit RGB を ImGui の RGBA 表現に変換する
constexpr ImVec4 rgb(
    unsigned int value,
    float alpha = 1.0f)
{
    return ImVec4(
        static_cast<float>((value >> 16) & 0xffu) / 255.0f,
        static_cast<float>((value >>  8) & 0xffu) / 255.0f,
        static_cast<float>( value        & 0xffu) / 255.0f,
        alpha
    );
}

// RGB 成分を維持したままアルファ値を変更する
constexpr ImVec4 with_alpha(ImVec4 color, float alpha)
{
    color.w = alpha;
    return color;
}

void apply_viewer_theme()
{
    ImGuiStyle& style = ImGui::GetStyle();
    ImGui::StyleColorsDark(&style);

    // カラーパレット
    constexpr ImVec4 background        = rgb(0x171614);
    constexpr ImVec4 background_raised = rgb(0x1c1b19);
    constexpr ImVec4 panel             = rgb(0x262421);
    constexpr ImVec4 surface           = rgb(0x35322e);
    constexpr ImVec4 surface_hover     = rgb(0x4b4740);
    constexpr ImVec4 surface_active    = rgb(0x5d574d);

    constexpr ImVec4 border            = rgb(0x3f3b35);
    constexpr ImVec4 muted             = rgb(0x746d61);
    constexpr ImVec4 text_disabled     = rgb(0x918b80);
    constexpr ImVec4 text              = rgb(0xe6e2dc);

    constexpr ImVec4 accent            = rgb(0xc69a61);
    constexpr ImVec4 accent_hover      = rgb(0xdcb47e);
    constexpr ImVec4 accent_active     = rgb(0xa47d4d);

    constexpr ImVec4 transparent       = rgb(0x000000, 0.0f);

    ImVec4* colors = style.Colors;

    // テキスト
    colors[ImGuiCol_Text]           = text;
    colors[ImGuiCol_TextDisabled]   = text_disabled;
    colors[ImGuiCol_TextLink]       = accent;
    colors[ImGuiCol_TextSelectedBg] = with_alpha(accent, 0.30f);
    colors[ImGuiCol_InputTextCursor] = text;

    // 背景
    colors[ImGuiCol_WindowBg]       = panel;
    colors[ImGuiCol_ChildBg]        = transparent;
    colors[ImGuiCol_PopupBg]        = panel;
    colors[ImGuiCol_MenuBarBg]      = background_raised;

    // 境界線
    colors[ImGuiCol_Border]         = border;
    colors[ImGuiCol_BorderShadow]   = transparent;

    // 入力欄
    colors[ImGuiCol_FrameBg]        = surface;
    colors[ImGuiCol_FrameBgHovered] = surface_hover;
    colors[ImGuiCol_FrameBgActive]  = surface_active;

    // タイトルバー
    colors[ImGuiCol_TitleBg]          = background_raised;
    colors[ImGuiCol_TitleBgActive]    = panel;
    colors[ImGuiCol_TitleBgCollapsed] = background;

    // ボタン
    colors[ImGuiCol_Button]        = surface;
    colors[ImGuiCol_ButtonHovered] = surface_hover;
    colors[ImGuiCol_ButtonActive]  = surface_active;

    // ヘッダ・選択可能な項目
    colors[ImGuiCol_Header]        = surface;
    colors[ImGuiCol_HeaderHovered] = surface_hover;
    colors[ImGuiCol_HeaderActive]  = surface_active;

    // チェックボックス
    colors[ImGuiCol_CheckMark]           = accent;
    colors[ImGuiCol_CheckboxSelectedBg]  = surface_hover;

    // スライダー
    colors[ImGuiCol_SliderGrab]       = accent;
    colors[ImGuiCol_SliderGrabActive] = accent_hover;

    // スクロールバー
    colors[ImGuiCol_ScrollbarBg]          = background_raised;
    colors[ImGuiCol_ScrollbarGrab]        = surface_hover;
    colors[ImGuiCol_ScrollbarGrabHovered] = surface_active;
    colors[ImGuiCol_ScrollbarGrabActive]  = muted;

    // タブ
    colors[ImGuiCol_Tab]                       = background_raised;
    colors[ImGuiCol_TabHovered]                = surface_hover;
    colors[ImGuiCol_TabSelected]               = surface;
    colors[ImGuiCol_TabSelectedOverline]       = accent;
    colors[ImGuiCol_TabDimmed]                 = background;
    colors[ImGuiCol_TabDimmedSelected]         = panel;
    colors[ImGuiCol_TabDimmedSelectedOverline] = muted;

    // セパレータ
    colors[ImGuiCol_Separator]        = border;
    colors[ImGuiCol_SeparatorHovered] = muted;
    colors[ImGuiCol_SeparatorActive]  = accent;

    // ウィンドウのリサイズ
    colors[ImGuiCol_ResizeGrip]        = with_alpha(muted, 0.30f);
    colors[ImGuiCol_ResizeGripHovered] = accent;
    colors[ImGuiCol_ResizeGripActive]  = accent_hover;

    // ドッキング
    colors[ImGuiCol_DockingPreview] = with_alpha(accent, 0.40f);
    colors[ImGuiCol_DockingEmptyBg] = background;

    // グラフ
    colors[ImGuiCol_PlotLines]            = text_disabled;
    colors[ImGuiCol_PlotLinesHovered]     = accent_hover;
    colors[ImGuiCol_PlotHistogram]        = accent;
    colors[ImGuiCol_PlotHistogramHovered] = accent_hover;

    // テーブル
    colors[ImGuiCol_TableHeaderBg]     = surface;
    colors[ImGuiCol_TableBorderStrong] = surface_hover;
    colors[ImGuiCol_TableBorderLight]  = border;
    colors[ImGuiCol_TableRowBg]        = transparent;
    colors[ImGuiCol_TableRowBgAlt]     = with_alpha(text, 0.035f);

    // ツリーノード
    colors[ImGuiCol_TreeLines] = border;

    // ドラッグ＆ドロップ
    colors[ImGuiCol_DragDropTarget]   = accent;
    colors[ImGuiCol_DragDropTargetBg] = with_alpha(accent, 0.15f);

    // 未保存状態
    colors[ImGuiCol_UnsavedMarker] = accent_active;

    // キーボードナビゲーション
    colors[ImGuiCol_NavCursor]             = accent;
    colors[ImGuiCol_NavWindowingHighlight] = with_alpha(text, 0.70f);
    colors[ImGuiCol_NavWindowingDimBg]     = with_alpha(background, 0.50f);

    // モーダルウィンドウ
    colors[ImGuiCol_ModalWindowDimBg] = with_alpha(background, 0.65f);
}

} // namespace

struct Window::Impl
{
    const std::thread::id owner_thread_ = std::this_thread::get_id();   // 現在のスレッドを識別する値を返す
    GLFWwindow*     window_             = nullptr;
    ImGuiContext*   imgui_context_      = nullptr;
    GLFWerrorfun    previous_error_callback_ = nullptr;
    
    // 初期化がどこまで成功したのかを記録するフラグ
    bool claimed_    = false;           // Window の利用権を取得できたかどうか
    bool callback_installed_ = false;   // 新しいコールバックを登録できたかどうか
    bool glfw_initialized_ = false;     // GLFW が初期化できたかどうか
    bool platform_initialized_ = false; // 
    bool renderer_initialized_ = false; // 
    bool frame_active_ = false;         // 
    bool check_gl_errors_ = false;      // OpenGL 周りの初期化が適切に行えたかどうか
    float dpi_scale_ = 0.0f;             // 
    ImGuiStyle base_style_{};
    detail::WindowTheme window_theme_;

    explicit Impl(const WindowOptions& options)
    {
        // 入力値の妥当性の検証
        if(options.width <= 0 || options.height <= 0 || options.title.empty() || options.title.find('\0') != std::string::npos)
        {
            throw std::invalid_argument("Window title and dimensions must be valid");
        }

        // Window の利用権を取得
        // window_active は atomic_bool
        // window_active の変更前の値を取得しつつ，true を代入する
        // Window は一つだけ起動するため， false であってほしい 
        // TODO: 本当にアトミック処理で良いのか？
        if(window_active.exchange(true))
        {
            throw std::logic_error("Only one viewer Window may be active");
        }

        // Window の利用権を取得できたことを記録
        claimed_ = true;

        try
        {
            // --------------
            // ImGui
            // --------------
            // 既存の ImGui コンテキストがないかどうか確認（共存させない）
            if(ImGui::GetCurrentContext() != nullptr)
            {
                throw std::logic_error("An ImGui context is already active");
            }

            // --------------
            // GLFW
            // --------------
            // 元のコールバックを保存し，新しいコールバックを登録
            previous_error_callback_ = glfwSetErrorCallback(report_glfw_error);
            callback_installed_ = true;

            // GLFW を初期化
            if (!glfwInit())
            {
                throw std::runtime_error(glfw_failure("glfwInit"));
            }

            glfw_initialized_ = true;

            // Window 生成時の条件を指定

            // 生成の条件をデフォルトの値に戻す
            glfwDefaultWindowHints();
            // OpenGL 4.5 を要求
            glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
            glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
            
            // 
            glfwWindowHint(
                GLFW_OPENGL_PROFILE, 
                GLFW_OPENGL_CORE_PROFILE    // プログラマブルパイプラインを使って描画するため
            );
            
            // Window を非表示にするかどうか
            glfwWindowHint(
                GLFW_VISIBLE, 
                options.visible ? GLFW_TRUE : GLFW_FALSE
            );

            // フレームbufferで MSAA を要求しない
            glfwWindowHint(GLFW_SAMPLES, 0);

            // window の作成
            window_ = glfwCreateWindow(
                options.width, 
                options.height, 
                options.title.c_str(), 
                nullptr,                // フルスクリーン表示に使用するモニタ (nullptr: 通常の window)
                nullptr                 // 依存する window
            );

            if(!window_)
            {
                throw std::runtime_error(glfw_failure("glfwCreateWindow"));
            }

            // テーマの設定
            window_theme_.update(window_);

            
            // OpenGL の描画状態，オブジェクトを扱うための実行環境 (コンテキスト) を作成
            glfwMakeContextCurrent(window_);

            // 
            glfwSetWindowSizeLimits(
                window_, 
                640, 420,                       // 最小サイズ
                GLFW_DONT_CARE, GLFW_DONT_CARE  // 最大サイズ (指定しない)
            );

            glfwSwapInterval(options.vsync ? 1 : 0);
            
            check_gl_errors_ = options.check_gl_errors;

            // --------------
            // ImGui のコンテキスト生成
            // --------------
            IMGUI_CHECKVERSION();
            imgui_context_ = ImGui::CreateContext();
            
            // ImGui の入出力の設定
            ImGuiIO& io = ImGui::GetIO();

            // 
            io.ConfigFlags |= 
                ImGuiConfigFlags_NavEnableKeyboard  // キーボードを使った UI 操作 
                | ImGuiConfigFlags_DockingEnable;   // ImGui ウィンドウのドッキング
            
            // マルチビューポートは無効化
            // GLFW を使った一つの OS ウィンドウ内で UI を管理する
            io.ConfigFlags &= ~ImGuiConfigFlags_ViewportsEnable;

            // レイアウトの保存，再利用は行わない
            io.IniFilename = nullptr;
            io.LogFilename = nullptr;
            
            io.ConfigWindowsMoveFromTitleBarOnly = true;
            
            // ImGui::StyleColorsDark();
            // ImGui::GetStyle().Colors[ImGuiCol_WindowBg].w = 1.0f;   // 背景は不透明
            apply_viewer_theme();

            // フォントの設定
            ImGui::GetStyle().FontSizeBase = 16.0f;
            configure_viewer_fonts(io);
            
            base_style_ = ImGui::GetStyle();                        // 一旦 base_style_ に設定を退避
            update_dpi();

            // GLFW を初期化
            // ImGui と GLFW を連携 (GLFW が ImGUI にイベントを伝える)
            if(!ImGui_ImplGlfw_InitForOpenGL(window_, true))
            {
                throw std::runtime_error("ImGui GLFW backend initialization failed");
            }
            platform_initialized_ = true;

            // OpenGL を初期化
            // ImGui の描画結果を OpenGL で描画するための初期化
            if (!ImGui_ImplOpenGL3_Init("#version 450 core"))
            {
                throw std::runtime_error("ImGui OpenGL backend initialization failed");
            }
            renderer_initialized_ = true;

            // OpenGL の描画に必要な GPU オブジェクトを生成
            if(!ImGui_ImplOpenGL3_CreateDeviceObjects())
            {
                throw std::runtime_error("ImGui OpenGL device-object creation failed");
            }
        }
        catch(...)
        {
            // コンストラクタが例外を投げて失敗した場合，デストラクタが呼ばれないので明示的に開放
            close_noexcept();
            throw;
        }
        
    }

    ~Impl() noexcept
    {
        // デストラクタはインストラクタを呼んだスレッドと同じスレッド（メインスレッド）で実行する
        if(std::this_thread::get_id() != owner_thread_)
        {
            std::fputs("Viewer Window must be destroyed on its creating main thread\n", stderr);
            std::terminate();
        }
        close_noexcept();
    }

    // Window を構築したスレッド (メインスレッド) であることを要求する
    void require_owner() const 
    {
        if(std::this_thread::get_id() != owner_thread_)
        {
            throw std::logic_error("Viewer Window is main-thread only");
        }
    }

    
    void activate() const
    {
        require_owner();
        if(glfwGetCurrentContext() != window_)
        {
            glfwMakeContextCurrent(window_);
        }
        ImGui::SetCurrentContext(imgui_context_);
    }

    void update_dpi()
    {
        // スケールの取得
        float x = 1.0f;
        float y = 1.0f;

        glfwGetWindowContentScale(window_, &x, &y);
        float scale = (std::max)(x, y);

        // スケールの有効性チェック
        if (!std::isfinite(scale) || scale <= 0.0f)
        {
            scale = 1.0f;
        }
        // 変化が微小なら無視
        if (std::abs(scale - dpi_scale_) < 0.001f)
        {
            return;
        }

        dpi_scale_ = scale;
        auto & style = ImGui::GetStyle();

        // 毎回 base_style_ で初期化し直すことで，誤差の累積を防ぐ
        style = base_style_;
        style.ScaleAllSizes(scale);
        style.FontScaleDpi = scale;
    }

    // 初期化済みのリソースを初期化とは逆順に開放する
    void close_noexcept() noexcept
    {

        if (window_)
        {
            glfwMakeContextCurrent(window_);
        }

        if(imgui_context_)
        {
            ImGui::SetCurrentContext(imgui_context_);
            if(frame_active_)
            {
                ImGui::EndFrame();
                frame_active_ = false;
            }
            if (renderer_initialized_)
            {
                ImGui_ImplOpenGL3_Shutdown();
            }

            if (platform_initialized_)
            {
                ImGui_ImplGlfw_Shutdown();
            }

            ImGui::DestroyContext(imgui_context_);

            imgui_context_ = nullptr;
        }

        renderer_initialized_ = false;
        platform_initialized_ = false;

        if (window_)
        {
            glfwDestroyWindow(window_);
            window_ = nullptr;
        }

        if (glfw_initialized_)
        {
            glfwTerminate();
            glfw_initialized_ = false;
        }

        if (claimed_)
        {
            if(callback_installed_)
            {
                glfwSetErrorCallback(previous_error_callback_);
                callback_installed_ = false;
            }
            window_active.store(false);
            claimed_ = false;
        }
        
    }

};

Window::Window(const WindowOptions& options) : impl_(std::make_unique<Impl>(options)) {}
Window::~Window() noexcept = default;

void Window::require_owner_thread() const { impl_->require_owner(); }

bool Window::should_close() const
{
    impl_->require_owner();
    return glfwWindowShouldClose(impl_->window_) != 0;
}

void Window::request_close()
{
    impl_->require_owner();
    glfwSetWindowShouldClose(impl_->window_, GLFW_TRUE);
}

void Window::wait_for_events()
{
    impl_->activate();
    glfwWaitEventsTimeout(0.05);
}

bool Window::begin_frame()
{
    impl_->activate();
    if (impl_->frame_active_)
    {
        throw std::logic_error("end_frame() is required before starting another frame");
    }

    glfwPollEvents();
    if(should_close())
    {
        return false;
    }

    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(impl_->window_, &width, &height);
    if ( glfwGetWindowAttrib(impl_->window_, GLFW_ICONIFIED) || width <= 0 || height <= 0)
    {
        wait_for_events();
        return false;
    }

    impl_->update_dpi();
    impl_->window_theme_.update(impl_->window_);

    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
    impl_->frame_active_ = true;
    return true;
}

void Window::end_frame()
{
    impl_->activate();
    if (!impl_->frame_active_)
    {
        throw std::logic_error("begin_frame() must succeed before end_frame()");
    }

    ImGui::Render();
    
    impl_->frame_active_ = false;
    int width = 0;
    int height = 0;
    glfwGetFramebufferSize(impl_->window_, &width, &height);

    if( width > 0 && height > 0)
    {
        glViewport(0, 0, width, height);
        glClearColor(0.06f, 0.06f, 0.06f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        if (impl_->check_gl_errors_)
        {
            const GLenum error = glGetError();
            if(error != GL_NO_ERROR)
            {
                throw std::runtime_error("OpenGL error: " + std::to_string(error));
            }
        }
        glfwSwapBuffers(impl_->window_);
    }
}

void Window::set_vsync(bool enabled)
{
    impl_->activate();
    glfwSwapInterval(enabled ? 1 : 0);
}

void Window::resize(int width, int height)
{
    impl_->require_owner();
    if (width <= 0 || height <= 0)
    {
        throw std::invalid_argument("Window dimensions must be positive");
    }
    glfwSetWindowSize(impl_->window_, width, height);
}

} // namespace renderer::viewer_ui 