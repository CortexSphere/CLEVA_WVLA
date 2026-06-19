import re

OBJECT_MAP = {
    "1": "the medium brown paper Luckin Coffee bag",
    "2": "the medium red-and-white paper Manner Coffee bag",
    "3": "the small plain brown paper bag",                 
    "4": "the medium yellow paper Meituan pharmacy bag",     
    "5": "the large red non-woven fabric stew bag",          
    "6": "the small blue plastic Labubu figure",             
    "7": "the small yellow plush Usachi toy",                
    "8": "the small yellow-green artificial plastic pineapple" 
}

def get_obj_description(obj_name):
    match = re.search(r'\d+', str(obj_name))
    if match and match.group() in OBJECT_MAP:
        return OBJECT_MAP[match.group()]
    return None

def get_task_index(task_name, obj_name):
    match = re.search(r'\d+', str(obj_name))
    if not match:
        return None
        
    obj_idx = int(match.group()) - 1  # 物体 1~8 映射为偏移量 0~7
    
    if "task1" in task_name.lower():
        # [STORE] 任务对应 0~7
        return obj_idx
    elif "task2" in task_name.lower():
        # [EXTRACT] 任务对应 8~15
        return obj_idx + 8
        
    return None

def get_task_instruction(task_name, obj_desc, prompt_style="short"):
    """基础单物品任务 Prompt"""
    if "task1" in task_name.lower():
        if prompt_style == "step_by_step":
            return (
                f"Task: Store {obj_desc} into the box. "
                f"Step 1: Move from the starting point to {obj_desc} on the desk. "
                f"Step 2: Grasp the object, lift it, and place it inside the yellow-white SpongeBob-themed box. "
                f"Step 3: Reach for the box lid and close it completely. "
                f"Step 4: Move the robotic arm back to the initial starting point."
            )
        elif prompt_style == "short":
            return f"[STORE]: Store {obj_desc} in the SpongeBob box and close the lid"
            
    elif "task2" in task_name.lower():
        if prompt_style == "step_by_step":
            return (
                f"Task: Retrieve {obj_desc} from the closed box. "
                f"Step 1: Move from the starting point to the handle of the yellow-white SpongeBob-themed box lid. "
                f"Step 2: Use the handle to pull and open the lid completely. "
                f"Step 3: Reach inside the box, grasp {obj_desc}, extract it, and place it on the desk outside. "
                f"Step 4: Move the robotic arm back to the initial starting point."
            )
        elif prompt_style == "short":
            return f"[EXTRACT]: Open the SpongeBob box and take out {obj_desc} to the desk"
            
    return None

def get_advanced_instruction(adv_type, target_objs, prompt_style="step_by_step"):
    """进阶泛化任务 Prompt 生成器"""
    if adv_type == "distractor":
        # 考察抗干扰：在多个物体中选择目标
        target_desc = get_obj_description(target_objs[0])
        base_instruction = get_task_instruction("task1", target_desc, prompt_style)
        
        if prompt_style == "step_by_step":
            return base_instruction + f" Ignore other objects on the desk"
        elif prompt_style == "short":
            return base_instruction + f" Ignore other objects"
        
    elif adv_type == "sequential":
        # 考察长程规划：连续收纳两个物体
        desc1 = get_obj_description(target_objs[0])
        desc2 = get_obj_description(target_objs[1])
        
        if prompt_style == "step_by_step":
            return (
                f"Task: Store both {desc1} and {desc2} into the box sequentially. "
                f"Step 1: Grasp {desc1} and place it into the yellow-white SpongeBob-themed box. "
                f"Step 2: Grasp {desc2} and place it into the same box. "
                f"Step 3: Close the box lid completely and return to the starting point."
            )
        elif prompt_style == "short":
            return f"Store {desc1} then {desc2} in the SpongeBob box and close it"
        
    elif adv_type == "composite":
        # 考察复合逆向逻辑：放进去关上，再打开拿出来
        desc = get_obj_description(target_objs[0])
        
        if prompt_style == "step_by_step":
            return (
                f"Task: First store {desc} into the box, then retrieve it back to the desk. "
                f"Step 1: Place {desc} inside the yellow-white SpongeBob-themed box and close the lid. "
                f"Step 2: Re-open the lid, extract {desc}, and place it back on the desk. "
                f"Step 3: Return to the starting point."
            )
        elif prompt_style == "short":
            return f"Put {desc} in the SpongeBob box and close it, then immediately open it and take {desc} back out"
            
    return None