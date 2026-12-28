"""Entry point: python -m youtube_transcript <url>"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
