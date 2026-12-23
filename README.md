# qbatl-lab

Phòng thí nghiệm chính xác (exact, `Fraction`) về **độ đo thiên lệch
(degree of bias) trong hệ đa tác tử xác suất chiến lược**: ai gây ra chênh
lệch kết quả giữa hai trạng thái chỉ khác thuộc tính nhạy cảm, ai ngăn được,
và các độ đo khác nhau kể câu chuyện khác nhau ra sao.

Cảm hứng từ bài *A Quantitative Strategic Logic for Reasoning about Bias in
Probabilistic Multiagent Systems* (arXiv:2612.36864, nộp 22/12/2026). Lab
chỉ đọc abstract nên **không** tái lập logic qBATL, chứng minh ExpTime hay
phân loại độ phức tạp PTime/NP/coNP của tác giả; mô hình dưới đây do lab tự
định nghĩa tường minh và mọi số liệu đều tự đo.

## Mô hình của lab

- Game ngẫu nhiên đồng thời horizon hữu hạn: các agent chọn hành động cùng
  lúc mỗi vòng, chuyển trạng thái là phân phối `Fraction` exact, payoff cuối
  là xác suất kết quả tốt. Hai trạng thái `s0`, `s1` chỉ khác thuộc tính
  nhạy cảm.
- Chiến lược thuần không nhớ: mỗi agent gán một hành động cho mỗi trạng
  thái. Chiến lược *mù thuộc tính* (attribute-blind) chơi cùng hành động ở
  `s0` và `s1`.
- Ba họ độ đo, đều exact: chênh lệch của profile cố định
  `|V^σ(s0) − V^σ(s1)|`; chênh lệch liên minh gây ra giữa hai xác suất liên
  minh bảo đảm được `|g_C(s0) − g_C(s1)|` với
  `g_C(s) = max_{σ_C} min_{σ_-C} V(s)`; và chênh lệch trường hợp xấu nhất
  nhỏ nhất liên minh bảo đảm được `min_{σ_C} max_{σ_-C} |V(s0) − V(s1)|`.
  Kèm biến thể liên minh bị giới hạn trong tập chiến lược admissible hữu
  hạn, đường biên Pareto (bảo đảm trạng thái tệ nhất, chênh lệch xấu nhất),
  và giá trị chiến lược hỗn hợp exact cho game một bước bằng liệt kê support.
- Kịch bản neo: duyệt vay — cán bộ (duyệt/từ chối) và môi trường kiểm toán
  (chặt/lỏng); thiên lệch có thể nằm trong kernel chuyển trạng thái hoặc
  sinh ra do chiến lược điều kiện hoá theo thuộc tính.

## Phát hiện chính (benchmark 8 bảng, ~6,6 giây)

- **Thiên lệch kernel truyền nguyên vẹn vào độ đo liên minh, nhưng chênh
  lệch tối đa thì không.** Kernel đối xứng: induced disparity của cán bộ
  đúng 0 (bảo đảm 1/2 cả hai trạng thái), nhưng profile phân biệt đối xử
  đạt chênh lệch 4/5. Kernel lệch `b` = 1/10, 1/5, 3/10 cho induced đúng
  bằng `b` (bảo đảm 1/2 so 1/2−b), trong khi max disparity kẹt 4/5 mọi `b`
  — độ đo "gây ra" đo đúng phần liên minh kiểm soát, độ đo cực trị đo cả
  phần nó không kiểm soát.
- **"Bảo đảm công bằng" rẻ nhất là san bằng xuống (levelling down).**
  Min-worst disparity của cán bộ là 0 ở mọi mức lệch — bằng cách từ chối
  tất cả, bảo đảm kết quả tốt cũng 0. Đường biên Pareto phơi bày cái giá:
  kernel lệch 1/5, đối thủ nhận biết thuộc tính, biên là (0, 0) và
  (3/10, 1/2) — muốn bảo đảm 3/10 cho trạng thái tệ nhất phải chấp nhận
  chênh lệch xấu nhất 1/2. Nhưng levelling down là hiện tượng của game có
  cấu trúc: census 60 game ngẫu nhiên chỉ 1 game có min-worst disparity
  đúng 0.
- **Ai điều kiện hoá theo thuộc tính mới là câu hỏi quyết định.** Kernel
  đối xứng nhưng môi trường kiểm toán nhận biết thuộc tính: biên Pareto
  (1/2, 3/10) — cán bộ mù hoàn toàn vẫn chịu chênh lệch 3/10 do phía kia
  chặt với `s1`, lỏng với `s0`. Ép môi trường mù thuộc tính: biên sụp còn
  một điểm (1/2, 0). Kernel đã lệch 1/5 thì mù hoá đối thủ chỉ giảm chênh
  lệch xấu nhất 1/2 → 1/5, đúng bằng lệch kernel — phần còn lại không ai
  xoá được bằng chiến lược.
- **Hai độ đo liên minh không có thứ tự cố định.** Census 60 game 2×2 ngẫu
  nhiên: induced > min-worst 8 game, < 36 game, = 16 game, gap trung bình
  −1/6. Liên minh lớn hơn có thể *giảm* induced disparity (31/60 game khi
  mở rộng từ {cán bộ} lên cả hai agent) vì bảo đảm tăng mạnh hơn ở trạng
  thái tệ hơn — "liên minh mạnh hơn gây lệch nhiều hơn" là sai.
- **Mù thuộc tính không xoá được thiên lệch kernel.** Liên minh mù vẫn
  induced > 0 ở 47/60 game ngẫu nhiên. Ngược lại, giới hạn admissible chỉ
  gồm chính sách mù trong game duyệt vay không đổi induced (vẫn 1/5), còn
  admissible chỉ gồm "duyệt `s0` duy nhất" thổi induced lên 1/2 và
  min-worst lên 4/5 — tập chiến lược được phép quyết định độ đo không kém
  gì game.
- **Lệch nhỏ lặp lại cộng dồn theo cấp số nhân.** Mỗi vòng `s1` mất thêm
  ε=1/10 khối lượng xác suất: chênh lệch sau H vòng đúng `1−(9/10)^H`
  exact — H=5 đã 0,41, H=10 là 0,65, H=20 là 0,88. Thiên lệch một bước
  "nhỏ" không còn nhỏ ở horizon dài.
- **Chiến lược hỗn hợp mua bảo đảm thật, nhưng không mua công bằng.**
  Giá trị hỗn hợp một bước hơn bảo đảm thuần tối đa 1/2, trung bình
  0,032, dương ở 15/80 trạng thái census. Nhưng induced disparity hỗn hợp
  trừ thuần trung bình −0,031 (dương 9, âm 17 trên 60 game) — trộn chiến
  lược nâng cả hai trạng thái không đều, dấu của hiệu chênh lệch là ngẫu
  nhiên.
- **Ai ngăn được phụ thuộc cấu trúc, không phụ thuộc vai.** Min-worst
  disparity trung bình census 40 game: {cán bộ} 0,506, {môi trường} 0,456,
  {cả hai} 0 — phía "môi trường" thường kiểm soát chênh lệch tốt hơn phía
  ra quyết định danh nghĩa.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 8 bảng
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact (`Fraction`) laboratory for degree-of-bias measures in concurrent
stochastic games, inspired by arXiv:2612.36864 (abstract only; the qBATL
logic and complexity results are not reproduced). Findings: kernel bias
passes through exactly into coalition-induced disparity while max disparity
saturates; the cheapest fairness guarantee is levelling down (disparity 0
at guarantee 0), exposed by a Pareto frontier; who conditions on the
sensitive attribute matters more than who decides — a blind decision-maker
still suffers disparity from an attribute-aware environment; induced and
min-worst disparities have no fixed order (8/36/16 census split) and larger
coalitions can shrink induced disparity; attribute-blindness cannot erase
kernel bias (47/60 random games); per-step bias ε compounds as
`1−(1−ε)^H`; mixed strategies buy guarantee (up to 1/2) but not fairness.
