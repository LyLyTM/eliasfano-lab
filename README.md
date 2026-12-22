# eliasfano-lab

Mã hoá Elias–Fano cho dãy số nguyên tăng dần, viết từ đầu bằng Python
thư viện chuẩn thuần: bitvector rank/select, truy cập ngẫu nhiên,
đếm/tiền nhiệm/kế nhiệm, giao hai dãy (two-pointer và galloping),
và benchmark không gian/tốc độ đối chiếu oracle vét cạn.

*English summary: a from-scratch Elias–Fano encoding of monotone
integer sequences in pure-stdlib Python — rank/select bitvector,
random access, predecessor/successor, galloping intersection —
with exact oracle tests and honest space/speed benchmarks against
fixed-width and delta-varint baselines.*

## Ý tưởng

Dãy tăng nghiêm ngặt gồm `n` giá trị trong vũ trụ `[0, U)` được tách
tại `l` bit thấp. Phần cao lưu dạng bitvector unary (giá trị thứ `i`
bật bit `high_i + i`), phần thấp đóng gói nguyên vẹn. Với
`l ≈ log2(U/n)`, tổng dung lượng khoảng `n·(2 + log2(U/n))` bit,
nhưng vẫn truy cập ngẫu nhiên và tìm kế nhiệm nhanh nhờ rank/select
trên bitvector phần cao. Đây là cấu trúc đứng sau posting list của
máy tìm kiếm và nhiều chỉ mục nén hiện đại.

Điểm khác bản giáo khoa trong repo này:

- **`l` tối ưu chính xác**: quét mọi `l` và cực tiểu hoá đúng
  `(max >> l) + n + n·l` theo giá trị lớn nhất thật, thay vì công
  thức `floor(log2(U/n))`.
- **`count_lt` qua select0**: phần cao `h_i` bằng số bit 0 trước bit
  1 thứ `i`, nên nhóm cùng phần cao được định vị bằng hai phép
  select0/rank1, rồi tìm nhị phân trên phần thấp đóng gói — không
  cần select1 cho mỗi bước dò như tìm nhị phân qua `access()`.
- **Kế toán bộ nhớ trung thực**: `storage_bits()` tính cả prefix
  popcount 64-bit mỗi block và làm tròn word, tách riêng khỏi
  `payload_bits()` lý thuyết.

## Phát hiện chính (benchmark 8 bảng, ~25 giây)

- **Không gian bám lý thuyết**: uniform `U=2^32, n=100000` đạt
  17,311 bit/phần tử so lý thuyết `2+log2(U/n)=17,390` và 32 bit cố
  định; quét mật độ `U/n = 1..2^24` cho đúng `2+log2(U/n)`
  bit/phần tử ở mọi mức.
- **`l` tối ưu chính xác thắng công thức giáo khoa** ở 1.349/2.000
  trường hợp ngẫu nhiên (hoà 651, thua 0), tiết kiệm trung bình
  0,916 bit/phần tử khi thắng, tối đa 8,977 — phần lớn đến từ việc
  giá trị lớn nhất thật nhỏ hơn vũ trụ khai báo.
- **Vũ trụ lỏng miễn phí với `l` tối ưu, đắt với `l` giáo khoa**:
  giá trị `<10^6`, khai `U=2^40` vẫn giữ 8,561 bit/phần tử với `l`
  tối ưu, nhưng `l` giáo khoa phình lên 27,000 bit/phần tử.
- **Elias–Fano thua delta-varint khi dữ liệu cụm**: phân phối
  clustered trong `U=2^32` tốn 17,671 bit/phần tử so varint
  1,008 byte/phần tử (EF/varint = 2,192×) vì `l` cố định không thích
  ứng khoảng trống lệch; ngược lại uniform EF chỉ bằng 0,81–0,84×
  varint và dãy đặc `range(n)` chỉ 0,250×.
- **Trùng lặp gần như miễn phí**: phép biến đổi `v_i + i` cho dãy
  không giảm giữ nguyên 9,570 bit/phần tử khi số giá trị phân biệt
  giảm từ 50.000 xuống 1.000 (n=50.000) — chi phí chỉ phụ thuộc
  `n` và giá trị lớn nhất.
- **Tốc độ Python thuần là giới hạn thật**: `access` chậm hơn list
  ~78×, `successor` chậm hơn `bisect` ~24× (đã nhanh hơn 3,3× nhờ
  đường select0 so với tìm nhị phân qua access). Đổi lại payload
  16,31 bit/phần tử so ~28+ byte/phần tử của list số nguyên Python.
  Cấu trúc này sinh ra cho C/C++; ở Python nó thắng về bộ nhớ,
  không thắng về tốc độ.
- **Galloping chỉ thắng khi lệch kích thước**: giao `|A|=100` với
  `|B|=200000` nhanh hơn two-pointer ~518× (2,45 ms so 1.268 ms),
  nhưng hai dãy bằng nhau thì galloping chậm hơn two-pointer ~1,7×
  và cả hai đều thua `set` của Python ở quy mô này.
- **Block rank/select**: prefix 64-bit mỗi 512 bit tốn phụ trội
  0,125 bit/bit (12,5%); block 2.048 giảm phụ trội xuống 0,031
  nhưng rank chậm hơn ~2,4×. Prefix 32-bit như bản C++ sẽ giảm một nửa
  phụ trội này.

## Chạy thử

```bash
python3 -m unittest discover -s tests   # 14 test, đối chiếu oracle
python3 benchmarks/benchmark.py         # 8 bảng benchmark
```

```python
from eliasfano import EliasFano

ef = EliasFano([3, 10, 11, 25, 1000, 999999])
ef.access(3)        # 25
ef.successor(26)    # 1000
ef.predecessor(26)  # 25
ef.count_lt(100)    # 4
ef.bits_per_element()
```

## Cấu trúc

- `eliasfano/core.py` — BitVector rank/select, đóng gói bit thấp,
  EliasFano, biến đổi dãy không giảm, giao two-pointer/galloping,
  baseline naive/varint.
- `tests/test_eliasfano.py` — 14 test đối chiếu oracle (`bisect`,
  `set`, vét cạn) gồm biên block 63/64/65/511/512/513, dãy đặc
  `l=0`, vũ trụ `2^32`, trùng lặp, giao lệch kích thước.
- `benchmarks/benchmark.py` — 8 bảng: census không gian theo phân
  phối, `l` tối ưu so giáo khoa, phạt vũ trụ lỏng, tốc độ truy vấn,
  giao dãy, đánh đổi block rank/select, chi phí trùng lặp, quét
  mật độ.

## Giới hạn và hướng tiếp

- Chỉ đọc/tĩnh: chưa có chèn/xoá, chưa có biến thể phân vùng
  (partitioned Elias–Fano) để thích ứng dữ liệu cụm — đó là hướng
  v0.2 tự nhiên nhất sau phát hiện clustered thua varint 2,2×.
- `select0`/`select1` dùng tìm nhị phân trên prefix block; bản C++
  dùng bảng tra cứu sẽ nhanh hơn hẳn.
- Chưa so với Roaring bitmap hay Stream VByte; mới so fixed-width
  và delta-varint LEB128.

Giấy phép MIT.
