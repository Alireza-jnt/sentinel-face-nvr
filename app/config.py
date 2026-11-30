import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SNAPSHOT_DIR = DATA_DIR / "snapshots"
STATIC_DIR = BASE_DIR / "static"
DB_PATH = DATA_DIR / "nvr.db"

# ساخت خودکار پوشه‌های مورد نیاز
DATA_DIR.mkdir(parents=True, exist_ok=True)
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

# تنظیمات موتور InsightFace
# برای سرعت بالا روی CPU: "buffalo_sc" | برای دقت حداکثری: "buffalo_l"
MODEL_PACK = os.getenv("FACE_MODEL_PACK", "buffalo_sc")
DET_SIZE = (640, 640)  # برای سیستم‌های ضعیف‌تر می‌توانید روی (320, 320) بگذارید

# تنظیمات پیش‌فرض استریم و تشخیص
DEFAULT_VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", "0")
DEFAULT_THRESHOLD = 0.45        # آستانه Cosine Similarity (معمولاً بین 0.35 تا 0.55)
PROCESS_EVERY_N_FRAMES = 2      # اجرای مدل روی هر ۲ فریم برای حفظ نرمی تصویر روی CPU
JPEG_QUALITY = 80

# تنظیمات جلوگیری از اسپم (Deduplication & Cooldown)
UNKNOWN_DEDUP_THRESHOLD = 0.48  # اگر چهره ناشناس شبیه کارت موجود در سایدبار بود، کارت تکراری نسازد
LOG_COOLDOWN_SECONDS = 10.0     # حداقل فاصله زمانی (ثانیه) برای ثبت لاگ تکراری از یک فرد
MAX_PENDING_UNKNOWNS = 20       # حداکثر تعداد کارت‌های ناشناس در صف سایدبار