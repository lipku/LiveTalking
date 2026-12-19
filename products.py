###############################################################################
#  Sample Product Catalog for LiveTalking Commercial / Livestream Showcase
###############################################################################

from typing import Optional


SAMPLE_PRODUCTS: list[dict] = [
    {
        "code": "001",
        "name": "Áo Polo Cotton Pique Cao Cấp",
        "brand": "CoolMate",
        "price": 299000,
        "price_display": "299.000đ",
        "description": (
            "Chất liệu 100% cotton pique thoáng khí, thấm hút mồ hôi tốt, "
            "form regular fit đứng dáng, cổ áo dệt dày không bai nhão sau nhiều lần giặt. "
            "Đủ size từ M đến 2XL với 4 màu cơ bản đen, trắng, xanh navy và be."
        ),
        "base_script": (
            "Mã 001 là Áo Polo Cotton Pique Cao Cấp của nhãn hàng CoolMate, "
            "chất vải 100% cotton pique cực kỳ thoáng mát, thấm hút mồ hôi tốt và giữ form chuẩn, "
            "giá ưu đãi hôm nay chỉ 299.000đ. Anh chị ưng mẫu này bình luận ngay mã 001 để shop giữ size nhé!"
        ),
        "action_audiotype": 4,
    },
    {
        "code": "002",
        "name": "Tai Nghe Bluetooth Chống Ồn Chủ Động SoundCore R50i NC",
        "brand": "Anker",
        "price": 549000,
        "price_display": "549.000đ",
        "description": (
            "Trang bị chống ồn chủ động ANC giảm tới 42dB, màng loa 10mm bass chắc khỏe, "
            "pin dùng liên tục 10 giờ và tổng 45 giờ kèm hộp sạc, kháng nước IP54, bảo hành chính hãng 18 tháng."
        ),
        "base_script": (
            "Mã 002 là Tai Nghe Bluetooth Chống Ồn Chủ Động SoundCore R50i NC từ nhãn hàng Anker, "
            "chống ồn 42 đề xi ben, pin nghe tới 45 giờ kèm hộp sạc và bảo hành chính hãng 18 tháng, "
            "giá chỉ 549.000đ. Cả nhà nhanh tay chốt mã 002 ngay trong phiên live hôm nay nhé!"
        ),
        "action_audiotype": 4,
    },
    {
        "code": "003",
        "name": "Serum Cấp Ẩm Phục Hồi Hyalu B5 30ml",
        "brand": "La Roche-Posay",
        "price": 890000,
        "price_display": "890.000đ",
        "description": (
            "Chứa Hyaluronic Acid kép và Vitamin B5 5% giúp cấp ẩm sâu, làm dịu da nhạy cảm "
            "và hỗ trợ phục hồi hàng rào bảo vệ da chỉ sau 1 tuần sử dụng, không gây bết dính."
        ),
        "base_script": (
            "Mã 003 là Serum Cấp Ẩm Phục Hồi Hyalu B5 30ml của nhãn hàng La Roche-Posay, "
            "kết hợp Hyaluronic Acid và Vitamin B5 giúp cấp ẩm sâu và phục hồi da nhạy cảm cực dịu nhẹ, "
            "giá hôm nay 890.000đ. Chị em cần tư vấn loại da cứ để lại bình luận mã 003 nha!"
        ),
        "action_audiotype": 4,
    },
    {
        "code": "004",
        "name": "Bình Giữ Nhiệt Inox 304 Metro Mug 475ml",
        "brand": "LocknLock",
        "price": 329000,
        "price_display": "329.000đ",
        "description": (
            "Thân bình inox 304 hai lớp cách nhiệt chân không, giữ lạnh tới 18 giờ và giữ nóng 6 giờ, "
            "nắp xoay chống tràn kèm tay cầm tiện lợi, phủ sơn tĩnh điện chống trầy xước."
        ),
        "base_script": (
            "Mã 004 là Bình Giữ Nhiệt Inox 304 Metro Mug 475ml chính hãng LocknLock, "
            "giữ lạnh suốt 18 giờ, giữ nóng 6 giờ, nắp chống tràn có tay cầm rất gọn khi mang đi làm, "
            "giá chỉ 329.000đ. Mọi người đặt hàng để lại mã 004 giúp em nhé!"
        ),
        "action_audiotype": 4,
    },
    {
        "code": "005",
        "name": "Sạc Dự Phòng Mỏng Nhẹ 10.000mAh Sạc Nhanh 22.5W",
        "brand": "Baseus",
        "price": 379000,
        "price_display": "379.000đ",
        "description": (
            "Dung lượng 10.000mAh hỗ trợ sạc nhanh PD 20W và QC 22.5W, tích hợp sẵn màn hình LED hiển thị phần trăm pin, "
            "kèm dây sạc Type-C gắn liền tiện mang theo đi du lịch hoặc công tác."
        ),
        "base_script": (
            "Mã 005 là Sạc Dự Phòng Mỏng Nhẹ 10.000mAh Sạc Nhanh 22.5W của nhãn hàng Baseus, "
            "có sẵn dây sạc Type-C và màn hình LED báo phần trăm pin cực kỳ tiện lợi, "
            "giá bán chỉ 379.000đ. Anh chị chốt đơn nhắn ngay mã 005 để shop lên đơn liền tay ạ!"
        ),
        "action_audiotype": 4,
    },
]


def get_sample_products() -> list[dict]:
    """Return a shallow copy of the sample product catalog."""
    return [dict(p) for p in SAMPLE_PRODUCTS]


def get_product_by_code(code: str) -> Optional[dict]:
    """Find a product by its code (e.g. '001')."""
    target = str(code or "").strip()
    for p in SAMPLE_PRODUCTS:
        if p["code"] == target:
            return dict(p)
    return None

