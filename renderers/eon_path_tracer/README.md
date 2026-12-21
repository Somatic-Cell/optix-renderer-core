# EON の方向サンプリング比較

各シーンで EON の BRDF を固定し，Cosine，公開 CLTC + Uniform，ATC-5 T0 Safe を比較する．
矩形光源では各手法で純粋な PT と NEE + MIS を別々に実行する．既存の設定でサンプラを省略した場合は従来の 2 手法のまま．

## ビルドと実行

リポジトリ直下の PowerShell で実行する．Antinoos には既存の `assets/antinoos/Antinoos_smooth.ply` を使用する．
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

## 再計測と Suzanne

ビルド後にリポジトリ直下から実行する．Python 3.8 以降の標準ライブラリだけを使う．

```powershell
$pt = '.\renderers\eon_path_tracer'
foreach ($scene in 'antinoos_compare', 'suzanne_uniform', 'suzanne_studio') {
    python "$pt\benchmark.py" --config "$pt\configs\$scene.json"
    if ($LASTEXITCODE -ne 0) { break }
}
```

- 既定は seed 1，2，3．増やす場合は例えば `--seeds 1 2 3 4 5 6` を付ける．`sampler` は `all` に固定し，積分器，解像度，spp，最大反射回数は設定に従う．`all` では seed ごとに 3 手法の測定順を巡回させる．seed 1 は従来順．旧版の実行ファイルを残してあれば，ビルド前にも Antinoos で同じスクリプトを使える．旧版の測定順は固定．
- 毎回 `output/eon_pt/benchmark/設定名_日時/` を新設する．各 seed の設定，EXR，統計 CSV のほか，集約前の `raw.csv` と集計した `summary.csv` を残す．`variance_ratio` は分散，`time_ratio` は GPU 時間，`cost_ratio` は分散 × GPU 時間 / spp の比．各値を seed 間で平均し，同じ積分器・画像・領域の CLTC + Uniform の平均で割る．分母が 0 なら空欄．ROI の時間は全画面の計測値．等 spp での時間効率の指標なので，必要に応じて `target_gpu_ms` を用いた計測でも確認する．
- Antinoos は従来の矩形光源，PT と NEE + MIS．巻き髪の `indirect/roi` と `beauty/full` を比較する．
- Suzanne は白色 EON，粗さ 1，960 × 768，50 spp，最大 50 回反射．2 条件でモデル・カメラ・材質・ROI は同一．両方とも環境光を BSDF サンプリングで積分する純粋な PT で，自己遮蔽と多重反射を含む．この条件は提案分布を比較するための追加実験．
- `suzanne_uniform.json` は単位白色の一様環境．光の当たる方向の偏りが小さいときの `beauty/roi`（額から眉付近）を評価する．白色 EON のため平均画像の陰影は弱い．滑らかな法線と幾何面の不一致による棄却や反射回数の上限があり，すべての画素が厳密に 1 に収束する設定ではない．
- `suzanne_studio.json` は上方が青白く下方が暖色の環境．全天の平均放射輝度を各色 1 に保って方向依存性を加えた．`beauty/full` と ROI の両方で傾向が残るか調べる．
- 環境光を使う場合は `light` を除いて `environment` を指定し，`renderer.integrator` を `"pt"` にする．ワールド方向の y 成分に従って `nadir`（−Y）から `zenith`（+Y）まで線形補間する．カメラから背景を直視した画素は黒で，反射後に環境へ到達した寄与を記録する．
- 両方の Suzanne 設定で `renderer.write_variance` を有効にした．`*_beauty_variance.exr` は画素ごとの経路寄与の標本分散を RGB で平均し，3 チャネルに同じ値を保存する．2 spp 以上で使える．分散を露出固定で比べる．表示の目安は beauty で −1 EV，分散画像で +3 EV．GT との誤差画像とは区別する．GPU 時間の計測後にホストで既存の統計から書き出す．

モデルは [KhronosGroup glTF-Sample-Assets の Suzanne](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Suzanne)（© 2017 UX3D，Norbert Nopper，[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)）．位置・頂点法線・三角形を抽出し，位置と法線が一致する頂点をまとめて `models/Suzanne.ply` に変換した．

### 一様入射での単一反射の分散

次の任意コマンドはシーンを読み込まず，白色 EON（ρ = r = 1）に対する 1 回の経路重み f cos / q の分散を出射角別に表示する．各サンプラの 2 次元入力を 1024 × 1024 に分け，中点で 1 次・2 次モーメントを数値積分する．これは光の方向による変動と可視性の影響を取り除いた診断値．実際の画像の分散比は上記の実験で確認する．通常の CTest 実行には含めない．

```powershell
.\build\bin\Release\renderer_eon_path_sampling_test.exe --variance
```

## 画像と統計

Antinoos の比較設定では 6 条件それぞれの `*_beauty.exr` と `*_indirect.exr`，共通の CSV 1 個を出力する．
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
- CLTC + Uniform は各交点で係数と混合確率を 1 回求める．変換前の単位ベクトルを u，t = Mu とすると順変換の立体角ヤコビアンは det(M) / |t|³ なので，CLTC で生成した標本では u.z と |t| を密度計算にも使う．一様ローブの標本と NEE の光源方向では従来通り逆変換を使う．いずれもクリップによる正規化と両ローブを含む混合 PDF．FP32 の丸め順は変わる．
- ATC-5 T0 Safe は提供された `shared/eon_atc5.h` の 43 定数の近似式を直接使う．学習元は [実験 e389de](https://github.com/Somatic-Cell/atsd-experiments/tree/0ba59a8812a7b69e469b663475befe8a8f14d042/results/eon-lut-20261221T105132Z-e389de/stage65)．各頂点で局所 wo と EON の粗さをそのまま `prepare` に渡し，NEE と経路継続で共有する．方位はヘッダ内で処理し，係数の照会だけを 89.999° までに制限する．一様分布の混合，PDF 下限，重みのクリップは使わない．
- 全手法で実際の RGB 反射率，方向，粗さを用いて同じ EON を評価する．経路重みは f_EON |cos θ| / q．ATC-5 の経路継続では `sample` の返す立体角 PDF を再利用する．NEE の光源方向では `pdf` を独立に評価する．
- NEE は 1 頂点につき矩形上の面積一様標本 1 個．立体角密度 pL = 距離² / (面積 × 光源側余弦)．光源側に pL² / (pL² + q²)，BSDF ヒット側に直前の q を使い q² / (pL² + q²) を掛ける．
- CPU テストは 3 手法の白色環境・矩形積分，ATC-5 の参照値と色付き Lambert 極限を検査する．GPU テストは CUDA 上でヘッダの FP32 数値例，90° 回転，法線，Lambert 極限，掠れ角を検査する．`ctest -V` で数値を表示できる．実際の OptiX 描画の検証は別途必要．
- r = 0 では 3 手法の方向分布は同じ余弦分布になる．ATC-5 は円板座標の写像や回転が異なるので，同じ seed でも画素ごとの完全一致は要求しない．`max_bounces = 1` では間接光は黒になる．
