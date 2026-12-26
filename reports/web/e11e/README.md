# E11e · Kiểm tra website sau phát hành

Ngày 26/12/2026, [Canh Rừng](https://canh-rung.pages.dev/) chạy trên Cloudflare Pages, phiên bản `315cd545`. Trang dùng cùng mã xử lý ảnh và cùng mô hình đã [đối chiếu WebGPU với PyTorch ở E11d](../e11d/README.md).

- Tải qua HTTPS thành công 15/15 tài nguyên, nội dung từng tệp khớp bản dựng. Cloudflare áp dụng quy tắc trong `_headers`. Mô hình 10.913.933 byte và thư viện WASM 23.824.254 byte. MIME của WASM là `application/wasm`.
- Các đường dẫn thử cho trang kiểm tra, nhãn đối chiếu, ảnh validation, checkpoint và API nội bộ đều trả nội dung trang chủ. Không có dữ liệu nội bộ ở các đường dẫn đó.
- Dùng mô hình và cấu hình tải từ trang chính, chạy ONNX Runtime Web trên WASM bằng Node với RGB của ảnh AoF04430. Kết quả khớp PyTorch theo giới hạn E11d, có cảnh báo và hai hộp. Không gửi ảnh lên Cloudflare.
- Chưa thao tác trực tiếp giao diện, webcam hoặc video trên tên miền công khai. Kiểm tra này không đo thời gian hoạt động dài hạn.

[Kiểm tra tệp và HTTP](checks.json) · [Kết quả WASM](wasm.json) · [Quy trình cập nhật](../../../docs/deployment/cloudflare.md)
