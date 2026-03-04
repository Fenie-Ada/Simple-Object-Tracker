**Simple object tracker built with OpenCV**


**Key Points**
1. This project uses the Centroid Tracking algorithm.
   
2. Steps involved
   i. Detect the objects (cups) in the image and calculate their centroids.
   ii. Track the objects as it moves around in the video and print the associated id with them.

3. A deep-learning object detection model is used here to detect cups.

4. Euclidean distance is used to compute the distance between every existing tracked centroid and every new detected centroid
   The smaller the euclidean distance of new object to the old object, the more are the chances of it being the same old object.

5. Webcam video stream is used in this project to do object tracking.


**Command to run (VSCode IDE, GitBash terminal)**
python object_tracker.py


**Pipeline**
1. Camera captures a frame
2. OpenCV processes the image (resizes it, prepares it)
3. MobileNet SSD looks at it (the AI model scans for objects)
4. Results come back (it says "that's a person, that's a car")
5. Boxes are drawn on the screen around the object specified for tracking (cup)


**Result:**
![Demo](cup%20tracking.gif)


**Note**
There could be object id switching if the objects overlap each other
