@echo off
REM One-click XLM-RoBERTa fine-tuning (review §4.2)
REM Installs ML dependencies, then trains on the Moodle log in data\
cd /d "%~dp0"
echo === Installing ML dependencies (one-time, ~2 GB) ===
pip install "torch>=2.1" "transformers>=4.41" "datasets>=2.19" "scikit-learn>=1.4"
if errorlevel 1 goto :err
echo === Training XLM-RoBERTa (CPU: ~30-60 min, GPU: a few minutes) ===
python -m app.classifier.train_roberta
if errorlevel 1 goto :err
echo.
echo Done. The app will use the fine-tuned model automatically
echo (the dashboard will show classifier backend: roberta).
pause
exit /b 0
:err
echo Training failed - see the error above.
pause
exit /b 1
