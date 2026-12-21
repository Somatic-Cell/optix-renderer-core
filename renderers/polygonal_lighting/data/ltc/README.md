# GGX LTC tables

Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt.
[Real-Time Polygonal-Light Shading with Linearly Transformed Cosines](https://eheitzresearch.wordpress.com/415-2/).
ACM Transactions on Graphics 35(4), SIGGRAPH 2016.

[公開データと生成コード](https://github.com/selfshadow/ltc_code/tree/31e5e96b54f98f33098f8503003119ba2231a1c6/fit)
の `results/ltc_1.dds` と `results/ltc_2.dds` を使用した．再配布条件は
[LICENSE.txt](LICENSE.txt) を参照．バイナリの配布時にもこのライセンスを同梱する．

| 埋め込みデータ | 元 DDS の Git blob ID | 内容 |
|---|---|---|
| ltc_1.inc | e4465d227010c51c378fa6fd1e8015325e511852 | 逆行列の 4 成分 |
| ltc_2.inc | 64e6b532e1dc95c2bc8940bc1aa4914b6bb5580f | GGX の振幅，Schlick の補正項，未使用，球の補正項 |

各 DDS は 64 × 64 の RGBA16F．128 バイトのヘッダを除き，残りを先頭から
リトルエンディアンの 16 ビット整数として読んで 16 進の初期化子にした．
再フィッティング，精度変換，上下反転，色変換は行っていない．

公開実装の `fit/fitLTC.cpp` と `webgl/shaders/ltc/ltc_quad.fs` に従い，
列は知覚的粗さ，行は `sqrt(1 - N·V)` に対応する．両座標を
`(63 * u + 0.5) / 64` でテクセル中心へ移して線形補間する．
1 枚目の RGBA を (a, b, c, d) とすると，逆行列の作用は
`(x, y, z) → (a*x + c*z, y, b*x + d*z)`．
2 枚目の RG から `F0 * R + (1 - F0) * G` を計算する．
