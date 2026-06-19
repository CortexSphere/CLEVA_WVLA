class BenchmarkSuite:
    def __init__(self, trials_per_case=5):
        self.trials = trials_per_case
        self.cases = []

    def generate_basic_suite(self):
        # Task 1: 8 objects * 5 obj_poses * 2 box_poses = 80 cases
        for obj_id in range(1, 9):
            for obj_pose in range(1, 6):
                for box_pose in range(1, 3):
                    self.cases.append({
                        "category": "Basic_Task1",
                        "task": "task1",
                        "obj": str(obj_id),
                        "setup": f"Obj Pose {obj_pose}, Box Pose {box_pose}"
                    })
        # Task 2: 8 objects * 2 box_poses = 16 cases
        for obj_id in range(1, 9):
            for box_pose in range(1, 3):
                self.cases.append({
                    "category": "Basic_Task2",
                    "task": "task2",
                    "obj": str(obj_id),
                    "setup": f"Obj inside box, Box Pose {box_pose}"
                })

    def generate_advanced_suite(self):
        # Category 1: Distractor (2, 3, 4 objects)
        distractor_groups = [
            ("1", ["1", "2"]), ("2", ["1", "2"]),
            ("3", ["3", "4", "5"]), ("4", ["3", "4", "5"]), ("5", ["3", "4", "5"]),
            ("6", ["6", "7", "8", "1"]), ("7", ["6", "7", "8", "1"]), 
            ("8", ["6", "7", "8", "1"]), ("1", ["6", "7", "8", "1"])
        ]
        for target, group in distractor_groups:
            self.cases.append({
                "category": "Adv_Distractor",
                "task": "distractor",
                "obj": [target],
                "setup": f"Target: {target}, Distractors: {group}. All at Pose 1."
            })
            
        # Category 2: Sequential
        seq_groups = [["1", "4"], ["2", "3"], ["5", "6"], ["7", "8"]]
        for group in seq_groups:
            self.cases.append({
                "category": "Adv_Sequential",
                "task": "sequential",
                "obj": group,
                "setup": f"Store {group} sequentially. All at Pose 1."
            })

        # Category 3: Composite (Task 1 + Task 2)
        for obj_id in range(1, 9):
            self.cases.append({
                "category": "Adv_Composite",
                "task": "composite",
                "obj": [str(obj_id)],
                "setup": f"Obj {obj_id} at Pose 1, Box at Pose 1."
            })

    def get_all_trials(self):
        """展平为单次 trial 列表，共 585 项"""
        flat_list = []
        for case in self.cases:
            for trial_idx in range(1, self.trials + 1):
                flat_list.append({**case, "trial_num": trial_idx})
        return flat_list