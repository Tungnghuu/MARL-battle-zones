# MARL Battle Zones

Repository này chứa notebook thí nghiệm MARL cho Battle Zones và script đánh
giá nhiều policy theo hình thức đấu vòng tròn. Benchmark chạy các trận **hai
đội**; nhiều agent ở đây nghĩa là nhiều policy/thuật toán được đem ra so sánh,
không phải nhiều đội cùng xuất hiện trong một trận.

## Nội dung chính

- `notebooks/value_based/`: VDN/QMIX và các thí nghiệm E1–E5.
- `notebooks/policy_based/`: MAPPO và các biến thể P1–P4.
- `benchmark/round_robin.py`: đấu từng cặp policy, đổi bên đỏ/xanh và lưu JSON.
- `battle_zones.zip`: package môi trường dùng bởi benchmark.
- `submissions/`: checkpoint và kết quả đã có trong repository.

## Yêu cầu

- Python 3.10 trở lên.
- PyTorch.
- Các thư viện môi trường: NumPy, Gymnasium, PettingZoo và MAgent2.
- Pillow để ghi GIF.

Tạo virtual environment và cài các thư viện Python:

```bash
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy gymnasium pettingzoo magent2 pillow
```

Cài PyTorch phù hợp với máy từ hướng dẫn chính thức của PyTorch. Để dùng GPU,
cần bản PyTorch có CUDA và GPU NVIDIA tương thích. Kiểm tra nhận diện GPU:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Script tự nạp source từ `battle_zones.zip`; không cần giải nén thủ công. ZIP
phải chứa `battle_zones/__init__.py` ở gốc hoặc bên trong một thư mục con.

## Chạy benchmark

Từ thư mục gốc của repository:

```bash
python benchmark/round_robin.py \
  --battle-zones-zip ./battle_zones.zip \
  --policy <name>=path to file .pt \
  --policy <name>=path to file .pt \
  --agent-per-team <num_agents> \
  --settings <easy or hard> \
  --episodes <num_eposides> \
  --render-match easy hard \
  --output submissions/round_robin_results.json \
  --render-output submissions/combat.gif
```

Mỗi policy phải là TorchScript `.pt` có giao diện nhận observation dạng
`(N, 13, 13, 7)` và trả về logits cho 21 action. Có thể thêm nhiều dòng
`--policy TEN=DUONG_DAN.pt`. Tên policy cần duy nhất. `--random` thêm policy
random làm đối thủ tham chiếu.

Theo mặc định, policy TorchScript chọn action bằng `argmax`. Dùng
`--sample-actions` để lấy mẫu từ logits. `--episodes` là số trận cho mỗi cặp
policy ở mỗi bên. Benchmark dùng cùng dải seed cho các cặp và đổi màu đội để
giảm thiên lệch vị trí. `--settings` nhận `easy`, `hard`, hoặc cả hai.

Số agent mỗi đội mặc định là 81. Chọn mức khác bằng `--agents-per-team`; bản
Battle Zones hiện tại hỗ trợ số chính phương từ 16 trở lên (16, 25, 36, 49,
64, 81, ...), vì môi trường xếp agent thành đội hình vuông. Ví dụ để dùng 25
agent mỗi đội:

```bash
python benchmark/round_robin.py \
  --battle-zones-zip ./battle_zones.zip \
  --policy mappo=submissions/mappo_easy.pt \
  --policy opponent=submissions/mappo_hard.pt \
  --agents-per-team 25 \
  --settings easy --episodes 20
```

### Chạy bằng GPU

Thêm `--device cuda` (NVIDIA) hoặc `--device mps` (máy Apple Silicon được hỗ trợ):

```bash
python benchmark/round_robin.py \
  --battle-zones-zip ./battle_zones.zip \
  --policy mappo=submissions/mappo_easy.pt \
  --random --settings easy hard --episodes 20 \
  --device cuda \
  --output submissions/round_robin_results.json
```

GPU được dùng để suy luận policy TorchScript. Mô phỏng Battle Zones vẫn chạy
trên CPU. Nếu thiết bị tăng tốc không khả dụng, bỏ tùy chọn `--device` để chạy CPU.

### Ghi lại combat thành GIF

Thêm `--render-match TEN_DO_DO TEN_DO_XANH`. Hai tên phải trùng với tên đã
khai báo qua `--policy` hoặc tên `random`. Ví dụ:

```bash
python benchmark/round_robin.py \
  --battle-zones-zip ./battle_zones.zip \
  --policy mappo=submissions/mappo_easy.pt \
  --random \
  --render-match mappo random \
  --render-setting easy \
  --render-output submissions/combat.gif
```

Policy thứ nhất điều khiển đội đỏ. GIF được lưu ở đường dẫn
`--render-output`; trận ghi hình dùng seed gốc của benchmark. Cần Pillow và
hàm render có trong package Battle Zones.

Để vừa xem trận trực tiếp trong cửa sổ Pygame vừa lưu GIF, thêm `--render-live`
và `--render-match`. GIF vẫn được lưu theo `--render-output`. Tốc độ hiển thị
mặc định là 8 lượt hình mỗi giây; chỉnh bằng `--render-fps`. Cài Pygame nếu máy
chưa có (`pip install pygame`):

```bash
python benchmark/round_robin.py \
  --battle-zones-zip ./battle_zones.zip \
  --policy mappo=submissions/mappo_easy.pt \
  --random \
  --render-match mappo random \
  --render-setting easy \
  --render-live --render-fps 12
```

Đóng cửa sổ sẽ ẩn phần hiển thị; trận vẫn chạy đến hết và GIF vẫn được lưu.
Khi bật `--render-live`, cửa sổ Pygame mở ngay lúc bắt đầu nạp môi trường và
policy. Trận mẫu chạy trước vòng benchmark; sau đó chương trình mới bắt đầu
các episode dùng để tính kết quả.

### Tham số thường dùng

```text
--battle-zones-zip PATH     Đường dẫn ZIP Battle Zones
--policy NAME=PATH          Thêm policy TorchScript (có thể lặp lại)
--random                    Thêm policy random
--settings easy hard        Mức môi trường cần đánh giá
--episodes N                Số trận cho mỗi cặp, mỗi bên (mặc định 20)
--seed N                    Seed gốc (mặc định 20261216)
--max-cycles N              Giới hạn chu kỳ trận (mặc định 500)
--agents-per-team N         Số agent mỗi đội (mặc định 81; số chính phương >=16)
--device cpu|cuda|mps       Thiết bị suy luận policy
--sample-actions            Lấy mẫu action thay vì argmax
--render-match RED BLUE     Ghi một trận thành GIF
--render-setting easy|hard  Mức dùng để ghi GIF
--render-output PATH        Đường dẫn file GIF
--render-live               Hiển thị trận trong cửa sổ Pygame
--render-fps N              Tốc độ hiển thị trực tiếp (mặc định 8)
--output PATH               Đường dẫn file JSON kết quả
```

MPS cần bản PyTorch có hỗ trợ Metal và `torch.backends.mps.is_available()` trả
về `True`.

## Đọc kết quả

JSON có một hàng cho mỗi matchup, mức môi trường và phía thi đấu. Các trường
chính gồm tỉ lệ thắng/hòa, phần trăm hạ gục, phần trăm tử trận và độ dài trận
trung bình. Khi đổi bên, policy đang được báo cáo ở `red_policy` sẽ luôn là
đội đỏ của hàng đó; xem `red_policy_side` để biết policy gốc của cặp được xếp
ở bên nào. Dùng các hàng của cùng một cặp để tổng hợp kết quả hai phía.

## Notebook thí nghiệm

Notebook bao gồm setup, huấn luyện, export policy và đánh giá theo giao thức
riêng của từng thí nghiệm. Benchmark round-robin là công cụ bổ sung để so sánh
các file TorchScript đã export; hiện nó không tự huấn luyện policy và không
thay đổi môi trường thành trận nhiều hơn hai đội.
