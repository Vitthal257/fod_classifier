# Automated Runway FOD Detection ✈️

## Project Overview

Foreign Object Debris (FOD) is any item on a runway that doesn't belong there—a loose bolt, a tool left by a mechanic, a piece of pavement, or even wildlife. FOD is responsible for billions of dollars in damage to aircraft engines and tires and has caused catastrophic accidents, like the Concorde crash in 2000. 

**Goal:** Create a system that uses a camera (mounted on a drone or ground vehicle) to automatically detect and locate FOD in real-time.

---

## The Object Detection Challenge

This is a classic "find a needle in a haystack" problem. You'll train a model to not just classify an image but to draw a bounding box around any potential FOD it finds. The model will need to be robust enough to:

- Find very small objects in a large, high-resolution image.
- Differentiate between actual FOD and normal runway features like tar lines, painted markings, and oil stains.
- Classify the type of FOD (e.g., `metal`, `plastic`, `organic`).

---

## How to Build It: The Software Plan

### Step 1: The Dataset (The Creative Challenge)

Finding a public, pre-made FOD dataset is very difficult. Therefore, the first and most interesting challenge is to create your own synthetic dataset. This is a fantastic computer science skill to learn.

1. **Gather Backgrounds:** Collect a few hundred high-resolution images of clean (or mostly clean) airport runways and taxiways.
2. **Gather FOD Objects:** Collect images of common FOD items with transparent backgrounds (PNG files). You can find these online or photograph them yourself. Think screws, wrenches, rocks, plastic fragments, etc.
3. **Combine Them Programmatically:** Write a Python script using OpenCV or the Pillow library to randomly paste the FOD objects onto your runway background images. For each generated image, your script must also create a corresponding label file that lists the class of the object and the coordinates of its bounding box. This process allows you to create a massive, perfectly labeled dataset for training.

### Step 2: Choose and Train an Object Detection Model

For real-time object detection, the best place to start is with the **YOLO (You Only Look Once)** family of models. It's incredibly fast, popular, and has many great tutorials.

- **Set Up YOLO:** You can use a framework like PyTorch or popular repositories like Ultralytics' YOLOv8. These tools are designed to work with the label format you created in Step 1.
- **Train the Model:** You will point the YOLO training script at your synthetic dataset. The model will learn to predict the bounding box coordinates and class for any FOD in an image.

### Step 3: Test and Validate

- **Test with a Webcam:** After your model is trained, write a Python script that loads your custom YOLO model. Create a "mini-runway" on your floor or a large piece of paper. Place small objects like screws and pebbles on it.
- **Run Live Detection:** Point your webcam at the mini-runway. Your script should process the video feed, draw bounding boxes around the objects it detects in real-time, and label them with the predicted class.

---

## Why This is a Great Project

- It solves a real-world, high-stakes problem in aerospace safety.
- It dives deep into a modern and powerful computer vision technique.
- The necessity of creating a synthetic dataset is a fantastic learning experience that is highly relevant in fields where data is scarce.