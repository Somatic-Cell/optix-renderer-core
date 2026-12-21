# EON の方向サンプリング比較

白い Antinoos の巻き髪で，EON BRDF を固定したまま方向の標本化を比較する実験用の OptiX パストレーサ．
既定の 1 回の CLI 実行で 4 条件を描く．ウィンドウは開かない．

## 実行

既存のリポジトリ直下で実行する．以前の `assets/antinoos/Antinoos_smooth.ply` を使用する．
モデルは同梱しない．polygonal_lighting，KT の LUT，ビューアのビルドは任意．

```powershell
cmake -S . -B build -DRENDERER_BUILD_EON_PATH_TRACER=ON
cmake --build build --config Release --target eon_path_tracer_cli
.\build\bin\Release\eon_path_tracer_cli\eon_path_tracer_cli.exe --config .\renderers\eon_path_tracer\configs\antinoos.json
```

初期設定は 960 × 1200，1画素 50 パス，最大 50 回反射，白色 EON（r = 1）．
以前の portrait と同じカメラとモデル変換を使う．明るい面光源を 1 枚，髪の斜め上に配置した．
白いキーライトの縦横を従来の 2 倍，放射輝度を約 1/4 とし，純粋な PT でも発光面に到達しやすくした．
光源は単一の片面発光の矩形．表は half_u × half_v の向きで，裏面は黒く不透明．
メッシュは定数 EON のみ，頂点法線があれば使用する．背景は黒．影と間接光を含む．

## 4 条件

| 出力名中の識別子 | BSDF 方向の生成 | 直接光 |
|---|---|---|
| pt_cosine | 余弦重み付き半球 | BSDF 経路の発光面ヒット |
| pt_cltc_uniform | CLTC と半球一様の混合 | BSDF 経路の発光面ヒット |
| nee_mis_cosine | 余弦重み付き半球 | NEE と BSDF の MIS |
| nee_mis_cltc_uniform | CLTC と半球一様の混合 | NEE と BSDF の MIS |

既定では `renderer` 内の `integrator` と `sampler` を省略して全条件を実行する．
どちらか一方または両方を指定して絞り込める．例えば次の設定では NEE と BSDF の MIS に限って両サンプラを比較する．

```json
"renderer": {
  "type": "eon_path_tracer",
  "width": 960,
  "height": 1200,
  "spp": 50,
  "max_bounces": 50,
  "seed": 1,
  "integrator": "nee_mis"
}
```

- `integrator` は `pt` または `nee_mis`．`sampler` は `cosine` または `cltc_uniform`．
- 各経路は画素中心を通る．PCG32 を標本番号と画素で初期化し，光源と BSDF に別のストリームを使う．条件間で乱数を対応させる．QMC，ロシアンルーレット，輝度クランプ，デノイズは使わない．
- `max_bounces` は散乱回数の上限．カメラから直接見える光源は 0 回，面で 1 回反射して光源に達すれば 1 回．上限回数の反射から光源に到達した寄与も含める．
- 幾何法線を使ってレイの原点をずらす．シェーディング法線を幾何面の表側にそろえ，出射方向と矛盾する場合は幾何法線を使う．幾何面の下へ向かった標本は寄与 0 で終了する．再抽選はしない．

## 出力と見方

出力先は `output/eon_pt/`．パスの末尾は `output.path` の拡張子を除いた部分と，spp，反射回数，seed，手法名から作る．
各条件で同じ経路から次の画像を集計する．線形 RGB，32 bit float EXR．

- `*_beauty.exr` は全寄与．
- `*_indirect.exr` は 2 回以上反射した成分だけを全標本数で割った値．間接光がゼロだった経路も標本数に含める．
- `*_stats.csv` は各画像について `full` と `roi` の統計を収録する．`roi` は画像左上を原点とする矩形で，巻き髪付近に合わせた初期値．画像サイズや構図を変更する際は調整または削除する．

最初に `image=indirect`，`region=roi` の行を同一の積分器内で比較する．
`mean_channel` は領域内の全 RGB 値の算術平均．`mean_sample_variance` は各画素・チャネルで Welford 法により求めた
経路寄与の不偏標本分散を平均した値．`estimated_rmse` は sqrt(mean_sample_variance / spp)．
同じ有限深度での期待値に対する確率誤差の目安で，GT との実測差や深度打ち切りのバイアスは含まない．
1 spp では分散と推定 RMSE は空欄．画像の空間分散は使用しない．
明るい経路の出現頻度が低い場合は単一 seed の分散推定も不安定になる．論文用には seed を変え，
手法間で平均が整合するか，傾向が複数の試行で再現するかを確認する．

`gpu_ms` は 1 spp のウォームアップを除いた OptiX launch の CUDA Event 時間の合計．
最大 4 spp ごとに分割して両画像と分散を同時に計算する．転送・ファイル保存・シーン構築は含まない．
同じ描画の 4 行に同じ時間を記録しているので合算しない．時間計測時は OptiX validation を無効にする．
出力名に照明・粗さ・画角は含めない．条件を変えて既存の結果を残す場合は `output.path` も変更する．

## 原論文との関係

[Portsmouth et al., EON, JCGT 2025](https://jcgt.org/published/0014/01/06/paper.pdf) §4，Listings 3–4，
Fig. 14 と[著者の GLSL](https://github.com/jamportz/EON-diffuse/blob/main/main.glsl) を参照した．
Fig. 14 で明記された r = 1，50 spp，50 bounces を初期値に採用した．モデル，光源，最大反射回数の数え方，
乱数生成，カメラ，NEE の有無は本実験の条件であり，原図の完全な再現を意図しない．

1. BSDF 内部の one-sample MIS では一様乱数 2 個のうち第 1 成分でローブ選択と区間の再写像を行う．
   返す立体角 PDF は q = (1 − p) q_CLTC + p / (2π)．p は公開の混合確率．
   実装は既存の EON の数値処理を共用する．区間は半開で，円板の切り取りは d の符号に従う．
   r = 0 では両サンプラが同じ余弦分布に退化する．
2. BSDF 評価は両サンプラとも解析的な方向アルベドを使う EON．スループットには f_EON |cos θ| / q を掛ける．
   解析照明に転用した CLTC の近似値は使わない．
3. NEE を使う場合は各反射で矩形上の面積一様標本を 1 個加える．光源の立体角密度は pL = 距離² / (面積 × 光源側余弦)．
   NEE 側には pL² / (pL² + q²)，BSDF ヒット側には q² / (pL² + q²) の重みを掛ける．
   これは本実験で選んだ power heuristic．CLTC と一様分布を別々にもう一度重み付けしない．

将来の ATSD 用の接続点は `shared/sampling.hpp` の `Proposal::sample` と `Proposal::pdf`．
同一の正規化された立体角密度を返し，評価対象の BRDF は変えない．LUT か有理式かは未決定のままにしている．

## 最小限の確認

```powershell
cmake --build build --config Release --target renderer_eon_bsdf_test renderer_eon_path_sampling_test
ctest --test-dir build -C Release -R '^(eon_bsdf|eon_path_sampling)$' --output-on-failure
```

CPU の矩形光源テストでは元の EON を面積測度で積分した値と，両提案分布による PT および MIS の推定値を照合する．
GPU での簡単な対照実験には roughness = 0（同じ積分器内で両手法が一致）や max_bounces = 1（間接光が黒）を使える．
