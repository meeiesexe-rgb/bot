# gunicorn.conf.py
# -----------------
# Gunicorn configuration loaded automatically when running:
#   gunicorn app:app
#
# Render sets the PORT environment variable (usually 10000).

import os

bind    = f"0.0.0.0:{os.getenv('PORT', '5000')}"
workers = 2
timeout = 120
loglevel = "info"
accesslog = "-"   # stdout
errorlog  = "-"   # stdout
