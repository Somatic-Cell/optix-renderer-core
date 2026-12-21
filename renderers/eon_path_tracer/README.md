# EON の方向サンプリング比較

Antinoos の同じシーンで EON の BRDF を固定し，Cosine，公開 CLTC + Uniform，ATC-5 T0 Safe を比較する．
各手法で純粋な PT と NEE + MIS を別々に実行する．既存の設定でサンプラを省略した場合は従来の 2 手法のまま．

## ビルドと実行

リポジトリ直下の PowerShell で実行する．モデルは既存の `assets/antinoos/Antinoos_smooth.ply` を使用する．
ビューワや外部 LUT は不要．

```powershell
cmake -S . -B build -DRENDERER_BUILD_EON_PATH_TRACER=ON -DBUILD_TESTING=ON -DRENDERER_ENABLE_GPU_TESTS=ON
cmake --build build --config Release --target eon_path_tracer_cli renderer_eon_path_sampling_test renderer_eon_atc5_gpu_test
ctest --test-dir build -C Release -R '^(eon_path_sampling|eon_atc5_gpu)$' --no-tests=error --output-on-failure

$exe = '.\build\bin\Release\eon_path_tracer_cli\eon_path_tracer_cli.exe'
& $exe --config .\renderers\eon_path_tracer\configs\antinoos_compare.json
```

`antinoos_compare.json` は `antinoos.json` と同じカメラ，メッシュ，白色 EON（r = 1），
片面発光の矩形光源 1 枚，960 × 1200，50 spp，最大 50 回反射，seed 1，巻き髪の ROI を使用する．
出力は `output/eon_pt/compare/` に分けた．旧設定で描いた画像は残る．

| renderer.sampler | PT の識別子 | NEE + MIS の識別子 |
|---|---|---|
| `cosine` | pt_cosine | nee_mis_cosine |
| `cltc_uniform` | pt_cltc_uniform | nee_mis_cltc_uniform |
| `atc5_t0_safe` | pt_atc5_t0_safe | nee_mis_atc5_t0_safe |

- `sampler` が `"all"` なら 3 手法，省略なら Cosine と CLTC + Uniform，表の値なら指定手法だけを実行する．
- `integrator` は `"pt"` または `"nee_mis"`．省略時は両方を実行する．
- `max_bounces` は反射回数の上限．カメラから光源への直視は 0 回．上限回数の反射から光源へ達する経路も含める．
- 各経路は画素中心を通る．PCG32 の BSDF 用乱数列を手法間と PT / NEE 間で対応させる．光源用は seed の入力とストリームを分離した．以前の版（c7d28b6）では両者の乱数対の第 1 成分が一致していたため，比較には全手法をこの版で再計測する．
- 頂点法線があれば使用し，レイの原点オフセットと反射半球の判定には幾何法線を使う．幾何面の下へ向いた標本は寄与 0 で終了する．ロシアンルーレット，QMC，再抽選，輝度クランプ，デノイズは使わない．

## 画像と統計

初期設定では 6 条件それぞれの `*_beauty.exr` と `*_indirect.exr`，共通の CSV 1 個を出力する．
EXR は線形 RGB，32 bit float．各画像に同じ露出を使う．最大値による画像別の正規化は避ける．
beauty は全寄与，indirect は 2 回以上反射した成分．寄与 0 の経路を含め，全標本数で割る．

最初に巻き髪付近の間接光を確認する．次のコマンドは初期設定用．

```powershell
$csv = '.\output\eon_pt\compare\antinoos_s50_b50_seed1_all_stats.csv'
Import-Csv -LiteralPath $csv |
    Where-Object { $_.image -eq 'indirect' -and $_.region -eq 'roi' } |
    Sort-Object -Property method |
    Format-Table -Property method,spp,gpu_ms,mean_channel,mean_sample_variance,estimated_rmse -AutoSize
```

1. 同じ積分器内で `mean_channel`（領域内の RGB 平均）の収束先を比べる．`full` は全画面，`roi` は左上原点の矩形．構図や解像度を変えた場合は ROI も見直す．
2. 等 spp では `mean_sample_variance` が小さいほどよい．各画素・チャネルで Welford 法により求めた経路寄与の不偏標本分散を領域平均した値．`estimated_rmse` は sqrt(mean_sample_variance / spp)．いずれも 1 spp では空欄．GT 画像との実測誤差や深度打ち切りのバイアスは含まない．
3. 時間効率の目安には `gpu_ms * mean_sample_variance / spp` を使う．単位時間あたりのパス数が安定しているとき，これが小さいほど同じ GPU 時間での推定誤差が小さい．ATC-5 の値を CLTC + Uniform の値で割れば 1 未満で ATC-5 有利．
4. 全画面の beauty でも同じ傾向かを確認する．外れ値に左右されるので，論文用には seed を変えて反復し，独立な高 spp 参照画像への誤差も別途測る．手法間で乱数を共有するため，手法間の標本は独立とはみなさない．

## 目標 GPU 時間をそろえる場合

`antinoos_compare.json` の `renderer` 内に `"target_gpu_ms": 1000,` を追加すると，**各条件ごとに** 約 1 秒を目標にする．正の整数ミリ秒を指定する．省略すれば等 spp．

- 1 spp のウォームアップ後，指定した `spp` を別 seed（最上位ビット反転）で予備計測する．本番用の spp を round(目標時間 × 予備 spp / 予備時間) で決定し，2 未満なら停止する．時間を長くして再試行する．
- 本番は元の seed，標本番号 0 から固定 spp で測る．予備計測の寄与は破棄する．本番の経路長に応じて打ち切らない．クロックの変動，整数丸め，最後のバッチの大きさ等により目標と実測はずれる．CSV の `spp` と `gpu_ms` で実際の条件を確認する．
- `gpu_ms` は本番の OptiX launch を CUDA Event で計った時間の合計．最大 4 spp ごとのバッチで，レイのトレース，係数計算，サンプリング，PDF，BRDF 評価，両画像と統計の集計を含む．シーン・パイプラインの準備，ウォームアップ，予備計測，ホストとの転送，保存は含まない．同じ描画の各行には同じ時間が入るので合算しない．時間計測時は OptiX validation を無効にする．
- この例の CSV は `antinoos_t1000ms_b50_seed1_all_stats.csv`．EXR 名には実際の spp も付く．光源，画角，粗さは名前に含まれない．条件を変えて結果を残す際は `output.path` を変える．

## 実装と確認範囲

各サンプラ専用の raygen が同じ経路追跡コードを使用する．OptiX のパイプラインと SBT はサンプラごとに準備し，シーンと加速構造を共有する．SBT に係数は載せない．

- CLTC + Uniform は [Portsmouth et al., EON, JCGT 2025](https://jcgt.org/published/0014/01/06/paper.pdf) §4，Listings 3–4 と[著者の GLSL](https://github.com/jamportz/EON-diffuse/blob/main/main.glsl) に基づく．第 1 乱数でローブ選択と再写像を行い，混合 PDF を用いる．Fig. 14 の r = 1，50 spp，50 bounces を採用した．モデル，照明，NEE の有無などは本実験の条件．
- ATC-5 T0 Safe は提供された `shared/eon_atc5.h` の 43 定数の近似式を直接使う．学習元は [実験 e389de](https://github.com/Somatic-Cell/atsd-experiments/tree/0ba59a8812a7b69e469b663475befe8a8f14d042/results/eon-lut-20261221T105132Z-e389de/stage65)．各頂点で局所 wo と EON の粗さをそのまま `prepare` に渡し，NEE と経路継続で共有する．方位はヘッダ内で処理し，係数の照会だけを 89.999° までに制限する．一様分布の混合，PDF 下限，重みのクリップは使わない．
- 全手法で実際の RGB 反射率，方向，粗さを用いて同じ EON を評価する．経路重みは f_EON |cos θ| / q．ATC-5 の経路継続では `sample` の返す立体角 PDF を再利用する．NEE の光源方向では `pdf` を独立に評価する．
- NEE は 1 頂点につき矩形上の面積一様標本 1 個．立体角密度 pL = 距離² / (面積 × 光源側余弦)．光源側に pL² / (pL² + q²)，BSDF ヒット側に直前の q を使い q² / (pL² + q²) を掛ける．
- CPU テストは 3 手法の白色環境・矩形積分，ATC-5 の参照値と色付き Lambert 極限を検査する．GPU テストは CUDA 上でヘッダの FP32 数値例，90° 回転，法線，Lambert 極限，掠れ角を検査する．`ctest -V` で数値を表示できる．実際の OptiX 描画の検証は別途必要．
- r = 0 では 3 手法の方向分布は同じ余弦分布になる．ATC-5 は円板座標の写像や回転が異なるので，同じ seed でも画素ごとの完全一致は要求しない．`max_bounces = 1` では間接光は黒になる．
