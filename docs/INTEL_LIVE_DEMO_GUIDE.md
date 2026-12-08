# Intel live demonstration guide

Run `bash scripts/launch_intel_demo.sh` from a KDE desktop terminal with XWayland `DISPLAY`. Close other camera applications. Run option **4** before rehearsal and check both model outputs and the gaze registry. Start each camera mode after exiting the previous mode with **Q**. Ctrl+C exits the launcher and its child.

For Care, put the laptop and phone on the same isolated demo LAN with client-to-client connectivity. Set a unique private demo token with at least 16 characters, enter it at the hidden terminal prompt and manually enter it at the phone login. The terminal prints the URL only. Use only synthetic, non-sensitive requests on HTTP. For HTTPS, export absolute paths via `ARGUS_DEMO_TLS_CERT` and `ARGUS_DEMO_TLS_KEY` and use a certificate the phone trusts and that matches the address. Keep Care open in the foreground. Select **Sound: All Requests** in the phone UI and check the test chime.

## Five-minute live sequence

| Time | Operator action |
| --- | --- |
| 0:00–0:35 | Launch **1** with the pre-rehearsed operator and camera position. Log in on the phone and show Care online. |
| 0:35–1:50 | Hold gaze on Water, then Cancel. Select Water again and Confirm. Show the request and chime on Care. Acknowledge and show the Assist status update. If gaze is blocked, label and use **M** for manual input. |
| 1:50–3:15 | Press **Q**, launch **2**, show DISARMED, then press **K**. Show directional gestures, open-palm STOP, and tracking-loss STOP. Show fist latch, release the fist, press **R** and show DISARMED. |
| 3:15–4:25 | Press **Q**, launch **3** and show landmarks, iris position, raw and filtered cursor, tracking confidence and timing. |
| 4:25–5:00 | Explain preserved model metrics, simulator-only mobility and the Pi deployment plan. |

## Ten-minute technical sequence

| Time | Operator action |
| --- | --- |
| 0:00–3:00 | Run **1**, demonstrate **C** personalized 16-point calibration, then show quality gating. Use **L** for Horizontal2, **N** for next page and **P** to pause scanning. If calibration needs longer, explain the workflow and keep the gate intact. |
| 3:00–4:45 | Confirm Water, acknowledge it from the phone and briefly toggle phone Wi-Fi. Restore Wi-Fi and verify the request history and connection status. If rehearsed, send Help and show the separate request acknowledgement and safety alert disposition. |
| 4:45–6:45 | Run **2** and demonstrate explicit arming, directions, palm STOP, tracking loss and fist/E-STOP reset. |
| 6:45–8:00 | Run **3** and explain normalized eye crops, screen mapping, smoothing and runtime timing. |
| 8:00–9:00 | Run **4** for manifests and tensor smoke inference. Explain the single-participant scope of Hand V2 accuracy and participant-held-out gaze evaluation. |
| 9:00–10:00 | Run **5** for the labelled synthetic safety lifecycle. Show that alert resolution preserves the independent E-STOP and local reset leaves the simulator disarmed. |

## Physical rehearsal and go/no-go

1. Seat a consenting operator at the laptop with even front light. Keep camera and screen fixed. Run **1**, press **C**, follow all targets and keep the head steady. Confirm the quality grade enables the intended layout before attempting gaze dwell. Look away or briefly occlude the camera and verify selection stops. Confirm and cancel in Focus4 and Horizontal2. Rehearse **M** twice to select manual mode and return to gaze.
2. Open the dashboard on the phone, verify unauthorized access redirects to login, enable audio, confirm a request, hear the chime and acknowledge it. Disconnect phone Wi-Fi until the UI reports reconnecting, reconnect to the same LAN, and verify history and acknowledgements survive. Check the phone's displayed physical STOP. Repeat with Help only if the staged acknowledgement and separate Resolve flow work in rehearsal.
3. Run **2** with no motor hardware attached. Clarify that **K** arms the on-screen simulation. Point up/forward, down/reverse, left and right, then show open palm. Remove the hand while moving and check STOP. Reacquire with an open palm. Show a closed fist, verify latch stays active after release, then press **R** and verify DISARMED. Arming again requires **K**.
4. In **3**, verify the rendered landmarks, both irises, calibration grade, raw vs filtered cursor, confidence, FPS and latency. Close and reopen once. Unplug the webcam between rehearsals and confirm live menu options return a clear error.
5. If the camera, gaze or LAN is unreliable, choose **6**. Use mouse dwell or click on Water then Confirm and show local request status. This mode is manual, camera-free and network-free. Use **4** and **5** to show actual model and synthetic safety checks. Rehearse the fallback separately before visitors arrive.
6. Raspberry Pi 4B readiness needs a separate bench session with a 64-bit OS and motors disconnected. From the Pi runtime directory activate its virtual environment, run `python scripts/diagnose_pi_runtime.py --probe-camera`, then run `python scripts/run_pi_deployment.py --config configs/pi4_deployment.json --mode communication_only --gaze-backend gazenet_ds_cnn_onnx --headless --max-frames 300`. Record CPU, RAM, thermals, camera timing and physical STOP.
