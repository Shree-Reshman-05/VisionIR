import os

bind = f"{os.getenv('HOST', '0.0.0.0')}:{os.getenv('PORT', '8000')}"
# Limit workers to 1 or 2 for heavy GPU models to prevent OOM errors
workers = 1
worker_class = "uvicorn.workers.UvicornWorker"

timeout = 300  # 5 minutes (heavy ML inference can take time)
keepalive = 5

errorlog = "-"
accesslog = "-"
loglevel = "info"
