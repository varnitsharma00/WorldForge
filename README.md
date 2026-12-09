
# WorldForge
### Action-Conditioned Generative World Model Simulator

## 1. Project Overview

WorldForge is an action-conditioned generative world model simulator designed to generate interactive video environments based on user actions.

The system aims to predict future visual states from previous frames and actions, maintaining spatial consistency and object permanence.

## 2. Problem Statement

Training robotics and autonomous navigation systems in real-world environments can be expensive, time-consuming and potentially dangerous.

Traditional simulation environments require manual 3D modelling, while conventional text-to-video systems do not provide reliable frame-by-frame action control.

WorldForge aims to address these challenges through an interactive, action-conditioned generative simulation system.

## 3. Project Objectives

- Generate future video frames based on user actions.
- Maintain object permanence and spatial consistency.
- Develop an action-conditioned Diffusion Transformer.
- Enable real-time interaction through WebRTC.
- Provide an interactive simulation playground.

## 4. Key Modules

1. Latent Video Tokenizer (3D Causal VAE)
2. Action-Conditioned DiT Engine
3. Consistency Distillation Pipeline
4. Interactive WebRTC Playground

## 5. Proposed Technologies

- Python
- PyTorch
- FastAPI
- WebRTC
- aiortc
- React.js
- HTML, CSS and JavaScript
- Gymnasium

## 6. Team Structure

| Member | Responsibility |
|---|---|
| Member 1 | Dataset and VAE |
| Member 2 | Action-Conditioned DiT |
| Member 3 | Backend, WebRTC and Agent API |
| Member 4 | Frontend and UI |

## 7. Project Architecture

React Frontend  
↓  
WebRTC Communication  
↓  
Python Backend  
↓  
Action-Conditioned DiT Engine  
↓  
Generated Latent Frames  
↓  
VAE Decoder  
↓  
Generated Video Output

## 8. Repository Structure

```text
WorldForge/
├── backend/
├── frontend/
├── data/
├── models/
├── notebooks/
├── research/
├── documentation/
├── tests/
├── README.md
└── requirements.txt
```

## 9. Development Status

**Current Phase:** Initial Setup and Planning

Project implementation is in progress.

## 10. Project Deliverables

- Source Code
- Technical Documentation
- Project Report
- Presentation
- Model Evaluation Results
- Final Demonstration
