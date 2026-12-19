import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from aiortc import RTCPeerConnection, RTCSessionDescription
from aiortc.sdp import candidate_from_sdp

router = APIRouter(tags=["WebRTC Signaling"])

logger = logging.getLogger(__name__)


@router.websocket("/ws/signaling")
async def signaling_endpoint(websocket: WebSocket):
    await websocket.accept()

    peer = RTCPeerConnection()
    pending_candidates = []

    @peer.on("track")
    def on_track(track):
        logger.info("Received remote %s track", track.kind)

    @peer.on("connectionstatechange")
    async def on_connection_state_change():
        logger.info("WebRTC connection state: %s", peer.connectionState)

    try:
        while True:
            raw_message = await websocket.receive_text()

            try:
                message = json.loads(raw_message)
            except json.JSONDecodeError:
                await websocket.send_json({
                    "type": "error",
                    "message": "Invalid JSON message"
                })
                continue

            if not isinstance(message, dict):
                await websocket.send_json({
                    "type": "error",
                    "message": "Message must be a JSON object"
                })
                continue

            message_type = message.get("type")

            if message_type == "offer":
                offer = message.get("offer")

                if (
                    not isinstance(offer, dict)
                    or not isinstance(offer.get("sdp"), str)
                    or not offer.get("sdp").strip()
                    or offer.get("type") != "offer"
                ):
                    await websocket.send_json({
                        "type": "error",
                        "message": "Invalid SDP offer"
                    })
                    continue

                try:
                    await peer.setRemoteDescription(
                        RTCSessionDescription(
                            sdp=offer["sdp"],
                            type=offer["type"]
                        )
                    )

                    for candidate in pending_candidates:
                        await peer.addIceCandidate(candidate)

                    pending_candidates.clear()

                    answer = await peer.createAnswer()
                    await peer.setLocalDescription(answer)

                    await websocket.send_json({
                        "type": "answer",
                        "answer": {
                            "sdp": peer.localDescription.sdp,
                            "type": peer.localDescription.type
                        }
                    })

                except (ValueError, TypeError, KeyError) as error:
                    logger.warning("Invalid SDP offer: %s", error)
                    await websocket.send_json({
                        "type": "error",
                        "message": "Could not process SDP offer"
                    })

            elif message_type == "ice-candidate":
                candidate_data = message.get("candidate")

                if candidate_data is None:
                    continue

                if not isinstance(candidate_data, dict):
                    await websocket.send_json({
                        "type": "error",
                        "message": "Invalid ICE candidate"
                    })
                    continue

                candidate_string = candidate_data.get("candidate", "")

                if not isinstance(candidate_string, str):
                    await websocket.send_json({
                        "type": "error",
                        "message": "Invalid ICE candidate"
                    })
                    continue

                if not candidate_string:
                    continue

                try:
                    candidate = candidate_from_sdp(
                        candidate_string.removeprefix("candidate:")
                    )
                    candidate.sdpMid = candidate_data.get("sdpMid")
                    candidate.sdpMLineIndex = candidate_data.get(
                        "sdpMLineIndex"
                    )

                    if peer.remoteDescription is None:
                        pending_candidates.append(candidate)
                    else:
                        await peer.addIceCandidate(candidate)

                except (ValueError, TypeError, AttributeError) as error:
                    logger.warning("Invalid ICE candidate: %s", error)
                    await websocket.send_json({
                        "type": "error",
                        "message": "Could not process ICE candidate"
                    })

            elif message_type == "controls":
                keys = message.get("keys", [])

                if not isinstance(keys, list) or not all(
                    isinstance(key, str) for key in keys
                ):
                    await websocket.send_json({
                        "type": "error",
                        "message": "Invalid controls payload"
                    })
                    continue

                logger.info("Received simulation controls: %s", keys)

            else:
                await websocket.send_json({
                    "type": "error",
                    "message": "Unsupported message type"
                })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")

    except Exception:
        logger.exception("WebRTC signaling error")

        try:
            await websocket.send_json({
                "type": "error",
                "message": "Internal signaling error"
            })
        except Exception:
            pass

    finally:
        await peer.close()