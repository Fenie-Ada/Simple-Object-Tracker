# centroid_tracker.py

import numpy as np

class CentroidTracker:
    def __init__(self, max_disappeared=50):
        self.next_obj_id = 0
        self.objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared

    def register(self, centroid):
        self.objects[self.next_obj_id] = centroid
        self.disappeared[self.next_obj_id] = 0
        self.next_obj_id += 1

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.disappeared[obj_id]

    def update(self, rects):
        if len(rects) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return self.objects

        input_centroids = np.zeros((len(rects), 2), dtype="int")
        for i, (x1,y1,x2,y2) in enumerate(rects):
            input_centroids[i] = (
                int((x1 + x2) / 2.0),
                int((y1 + y2) / 2.0)
            )

        if len(self.objects) == 0:
            for c in input_centroids:
                self.register(c)
        else:
            object_ids = list(self.objects.keys())
            object_centroids = np.array(list(self.objects.values()))

            D = np.linalg.norm(object_centroids[:,None] - input_centroids[None,:], axis=2)

            used_rows = set()
            used_cols = set()


            max_iterations = len(object_ids) * len(input_centroids) + 1
            iteration = 0

            while D.size > 0:
                iteration += 1
                if iteration > max_iterations:
                    break
                row, col = np.unravel_index(np.argmin(D), D.shape)
                if row in used_rows or col in used_cols:
                    D[row,col] = np.inf
                    continue
                used_rows.add(row)
                used_cols.add(col)

                centroid = object_ids[row]
                self.objects[centroid] = input_centroids[col]
                self.disappeared[centroid] = 0

                D[row,:] = np.inf
                D[:,col] = np.inf

            for row in range(len(object_ids)):
                if row not in used_rows:
                    oid = object_ids[row]
                    self.disappeared[oid] += 1
                    if self.disappeared[oid] > self.max_disappeared:
                        self.deregister(oid)

            for col in range(len(rects)):
                if col not in used_cols:
                    self.register(input_centroids[col])

        return self.objects