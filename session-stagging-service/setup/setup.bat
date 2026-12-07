cd ..
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt

echo APP_NAME= > .env
echo APP_HOST= >> .env
echo APP_PORT= >> .env
echo APP_DEBUG= >> .env
echo APP_RELOAD= >> .env

echo DB_URL=sqlite:///../database/meta-data.db >> .env
echo STORAGE_DIR=../footage-storage >> .env

echo STREAM_ID= >> .env
echo PLATFORM= >> .env
echo SOURCE= >> .env
echo SEGMENT_SECONDS= >> .env
echo FOURCC= >> .env
echo EXT= >> .env
echo RECONNECT_DELAY= >> .env
echo FALLBACK_FPS= >> .env
echo LOG_LEVEL= >> .env
echo CRON_INTERVAL_SECONDS= >> .env

type help.txt