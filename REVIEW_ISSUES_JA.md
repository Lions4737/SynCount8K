# 公開前の検討事項

元の研究コードを基準に、必要なパス・環境設定だけを公開用に移植する方針です。新しく作った共通推論CLIは取り除き、元のモデル別生成コードを入口にします。元ファイルの変更前コピーはリポジトリ外のローカル保管先に残し、公開側には元SHAと変更記録を置きます。画像、重み、元PDF、実行ログ、認証情報は公開物に含めません。

## 研究設定と結果の対応

1. **学習率（公開設定は決定済み）**：主3モデルは修正版1e-4を使う方針となり、Qwen wrapperを元2e-4から1e-4へ変更しました。過去のQwen重みは2e-4のログに由来する候補なので、既存結果との対応確認は残ります。値の変更だけで再現済みとは扱いません。
2. **バッチサイズ（公開設定は決定済み）**：元ジョブの実効global batch、SDXL32・FLUX4・Qwen8を維持します。論文の16という表記は、device batch、gradient accumulation、process数が分かる記載へ揃える必要があります。
3. **正確なFLUXモデル**：元コードはFLUX.2-klein-base-9Bです。論文の「klein 9B」がbase版かdistilled版かを明示する必要があります。
4. **FLUXのLoRA対象層**：元実装にはQKVとMLPの融合projectionが含まれます。厳密なattention-onlyという説明との対応を補足します。対象層を削ると既存重みの構成が変わります。
5. **論文の版とTable 1の出典**：提供された15ページPDFと、公開する最終版の記載を揃えます。各表のcheckpoint・step・元ジョブ・生成manifest・評価結果・timing CSVの対応表が必要です。特にQwenは出力直下の最終重みがなく、checkpoint-10000が候補です。
6. **Zero-shotの文型**：評価用にはprefixなしpark/table/streetの元16k版を選びました。この版は2,721件がon the streetで、論文はin the streetです。元文面は変更せず、シートとsource SHAを公開します。prefix付きや1.6k版はlegacyとして区別します。
7. **評価枚数・単位（決定済み）**：seen・zero-shotとも16,000画像、20カテゴリ×8個数×100行です。CSVシートを追加し、元JSONの1行を1画像jobとして扱います。追加の10倍生成は行いません。論文の「各prompt10枚」という記載はこの実評価と整合させる必要があります。
8. **推論・付録モデルの追加設定**：steps、guidance、seed、generation batch、sequence length、LoRA scale、precision、base model revisionを実際の元コードごとに記録します。論文に数値のない設定を論文指定と呼びません。元SDXLのseen入口には16k/100枚cell、native FLUX seen入口には160/1枚cell、SDXL LoRAの既定には800枚ablationの重みを選ぶものがあります。主実行例はcheckpointとmanifestを明示します。Turboもinitial profileはrank16/10000steps、expGはrank8/1000steps/lr1e-5/midで、論文のrank8/1000steps/lr1e-4と同一とは未確認です。native FLUX baselineとDiffusers LoRAは異なる実装を保持しており、時間比較ではこの差も確認します。

## 評価コードの収集と再現

9. **CountGD原評価コードの受取**：著者が別PCにあると確認済みで、後日追加待ちです。threshold0.40、画像平均Acc/MAE、入力カテゴリ・個数の読み取り、失敗画像の扱い、threshold sweep、YOLOv11比較を元実装と確認します。同梱のlegacy YOLOv8コードは代替評価器ではありません。
10. **画質評価原コードの受取**：GPT-5.2のpairwise judge、FID、NIQE、Aesthetic、CLIP Scoreは別PCから追加待ちです。別研究用の評価器で置き換えません。
11. **VLM評価条件**：元judgeのモデル・prompt、classだけを伝えてtarget countを見せない処理、A/B順序、画像前処理、比較回数、tieと失敗時の扱い、集計を確認します。API keyは環境変数で渡し、API費用を伴う実行は検証中に自動開始しません。
12. **画質指標の条件**：FIDの実画像参照集合・件数・前処理・統計、NIQEの実装、Aesthetic model、CLIP backboneと集計を確認します。元コードを受け取る前に同名の別指標で埋めません。
13. **CompBench**：元numeracy scorer、互換shim、準備・集計コードを含めますが、detector/model assetsと元checkoutの環境が必要です。論文の公式0.5+0.5スコア、Single/Multi/Overall集計、300-prompt補助スクリプトと本表の評価範囲を照合します。Single/Multi集計の元入口は追加確認が必要です。
14. **GenEval**：元scorer・summary・prompt metadataと生成入口を保持します。Mask2Former重み、MMDetection/MMCV等の元評価環境、prompt index、sample数、tag別集計を確認します。原resultsには手動で重複を除いたbackupがあり、最終結果の来歴と重複処理を確認します。元summarizerは自動dedupしません。異なるモデルの結果混在を避けるため、移植launcherではRESULTS_DIRの明示を必須にしました。detectorとOpenCLIP等の資産のversion/hash/取得条件も未固定です。
15. **時間計測**：元SDXL・CountGen等の計測コードを使用します。batch1、warmup、CUDA同期、model load・画像保存を除外する区間を揃えます。元SDXLはvanillaの既定が2枚/cell、LoRAが1枚/cell、warmup0、seed=-1の入口があります。CountGen側はCUDA同期がなく、scene選択がper-image seed設定より前の入口があります。zero-shot driverがphoto prefixを追加する挙動も保持しています。CountGen coreは元checkout依存で、新規upstream cloneとの同値性とコアの配布licenseが未確認です。公平比較の条件は別途確認します。一般生成コードのelapsed/secondsをTable 1の純推論時間として扱いません。元timing CSVと表の値の対応も未確定です。

## 移植と公開

16. **機能修正の確認**：FSDPの全rank保存・full-state収集・adapter復元、Qwen caption cacheの順序照合は元コードからの機能変更です。パスの移植と区別して記録し、GPUで保存・再開・生成まで確認します。Miyabiの1node1GPUに合わせてQwen wrapperへ複数ノード引数を追加し、キャッシュ事前生成を必須にしました。全Transformerを各GPUにloadしてから分割するため初期メモリにも注意が必要です。Qwenの現resumeはoptimizer/scheduler/RNGを含む完全復元ではありません。非標準設定ではvalidation_prompt利用時にvalidation_epochsを正値にする必要があり、FLUXのFSDP resume/古いcheckpoint削除も実機確認対象です。
17. **実行環境**：元SDXL/FLUXはPython3.12とNVIDIAコンテナの開発版PyTorchを利用していました。公開requirementsのPyTorch2.8候補は同一環境ではなく未検証です。元runtimeの記録、model/source revision、fresh install、短い学習、分散保存、評価を検証します。
18. **ライセンス**：元Hugging Face/FLUX/GenEvalの表記とライセンスを保持します。CompBenchのroot licenseと各依存component（NVIDIAのNC表記を含む）の再配布条件、新規helper・公開promptのlicenseを公開前に確認します。学習済み重みはモデル・サービス条件に従う別の公開判断です。
19. **公開物の最終点検**：固有絶対パス、認証情報、データ、モデル重み、private PDF、出力ログをGitに混ぜず、READMEの全入口と依存ファイルを照合します。元の実験フォルダは変更しません。まだGitHubへpushしていません。
20. **データ公開との切り分け**：GitHubはコードと公開可能なprompt・説明です。HFは公開metadataと手動審査付き画像を分ける計画です。画像の研究限定契約、所属・機関メール確認の担当、生成元サービス/所属機関の条件、metadataのlicenseはデータ公開時の残件で、コード整理のために画像を公開する必要はありません。

評価コードの追加待ちと、動作確認未実施を残したまま「全論文評価の再現が完了した」とは記載しません。
