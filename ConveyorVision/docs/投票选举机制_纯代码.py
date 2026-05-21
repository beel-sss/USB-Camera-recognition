def _handle_modbus_trigger(self) -> None:
    self._modbus_burst_mode = True
    self._modbus_burst_results = []
    self._modbus_burst_current = 0
    self._log_industry(f"[Modbus] ✅ 初始化完成，开始连拍 {self._modbus_burst_count} 次 (间隔100ms)")
    
    try:
        self._modbus_burst_single_shot()
    except Exception as e:
        self._log_industry(f"[Modbus] 连拍启动失败: {e}")
        self._modbus_burst_mode = False


def _modbus_burst_single_shot(self) -> None:
    if not hasattr(self, '_modbus_burst_mode') or not self._modbus_burst_mode:
        return
        
    if self._modbus_burst_current >= self._modbus_burst_count:
        self._finish_modbus_burst()
        return
    
    self._modbus_burst_current += 1
    current_shot = self._modbus_burst_current
    self._log_industry(f"[Modbus] ========== 连拍第 {current_shot}/{self._modbus_burst_count} 次 ==========")
    
    try:
        path = self.camera.save_snapshot(self.capture_dir)
        
        if path is None:
            self._log_industry(f"[Modbus] 第 {current_shot} 次拍照失败")
            self._modbus_burst_results.append(0)
        else:
            img = cv2.imread(str(path))
            
            if img is None:
                self._log_industry(f"[Modbus] 第 {current_shot} 次图片读取失败")
                self._modbus_burst_results.append(0)
            else:
                detect_img = img
                dets = self.engine.predict(detect_img, conf_threshold=self._current_conf_threshold(), iou_threshold=self._current_iou_threshold())
                
                if self._roi_rect is not None and dets:
                    rx, ry, rw, rh = self._roi_rect
                    ih, iw = img.shape[:2]
                    rx1 = max(0, min(rx, iw - 1))
                    ry1 = max(0, min(ry, ih - 1))
                    rx2 = max(0, min(rx + rw, iw))
                    ry2 = max(0, min(ry + rh, ih))
                    
                    filtered = []
                    for det in dets:
                        dx1, dy1, dx2, dy2 = det.xyxy
                        ix1 = max(dx1, rx1)
                        iy1 = max(dy1, ry1)
                        ix2 = min(dx2, rx2)
                        iy2 = min(dy2, ry2)
                        if ix1 < ix2 and iy1 < iy2:
                            filtered.append(det)
                    dets = filtered
                
                outcome = pick_best_detection(dets, self._current_conf_threshold(), self.catalog)
                
                if outcome.kind == "success":
                    item_id = outcome.item.id
                    item_name = outcome.item.name
                    self._modbus_burst_results.append(item_id)
                    self._log_industry(f"[Modbus] 第 {current_shot} 次结果: {item_name} (ID={item_id})")
                else:
                    self._modbus_burst_results.append(0)
                    self._log_industry(f"[Modbus] 第 {current_shot} 次结果: 未检测到有效目标 (kind={outcome.kind})")
    except Exception as e:
        self._modbus_burst_results.append(0)
        self._log_industry(f"[Modbus] 第 {current_shot} 次异常: {e}")
    
    self.root.after(100, self._modbus_burst_single_shot)


def _finish_modbus_burst(self) -> None:
    self._modbus_burst_mode = False
    
    results = self._modbus_burst_results
    self._log_industry(f"[Modbus] 连拍完成！结果: {results}")
    
    best_item_id = self._get_mode_value(results)
    
    item_name = "未知"
    for it in self.catalog.all_items():
        if it.id == best_item_id:
            item_name = it.name
            break
    
    if best_item_id == 0:
        item_name = "传送带无物品"
    
    modbus_status = 0 if best_item_id > 0 else 1
    
    self._log_industry(f"[Modbus] 最优结果: ID={best_item_id} | {item_name}")
    
    self._update_result_display_for_burst(results, best_item_id, item_name)
    
    if self._modbus_server and self._modbus_server.is_running:
        try:
            self._modbus_server.set_result(
                item_id=best_item_id,
                status=modbus_status,
                item_name=item_name,
                confidence=1.0
            )
            self.lbl_mb_result.config(
                text=f"连拍{len(results)}次: {results} → 最优ID={best_item_id} ({item_name})",
                foreground="green"
            )
            self._log_industry("[Modbus] 结果已发送到寄存器")
        except Exception as e:
            self._log_industry(f"[Modbus] 发送失败: {e}")


def _get_mode_value(self, values):
    if not values:
        return 0
    
    from collections import Counter
    counter = Counter(values)
    mode_value, count = counter.most_common(1)[0]
    
    return mode_value


def _update_result_display_for_burst(self, results, best_item_id, best_item_name):
    from collections import Counter
    
    result_details = []
    for i, item_id in enumerate(results, 1):
        name = "无/失败"
        for it in self.catalog.all_items():
            if it.id == item_id:
                name = it.name
                break
        if item_id == 0:
            name = "无物品"
        result_details.append(f"第{i}次: {name}")
    
    counter = Counter(results)
    vote_stats = []
    for item_id, count in counter.most_common():
        name = "未知"
        for it in self.catalog.all_items():
            if it.id == item_id:
                name = it.name
                break
        if item_id == 0:
            name = "无物品"
        
        is_winner = (item_id == best_item_id)
        marker = "✅" if is_winner else "  "
        vote_stats.append(f"{marker} {name}: {count}票 ({count}/{len(results)})")
    
    display_text = f"""📊 Modbus连拍投票结果

━━━━━━━━━━━━━━━━━━━
🎯 最优结果: {best_item_name}
   (ID={best_item_id})

📝 连拍详情 ({len(results)}次):
{chr(10).join(result_details)}

🗳️ 投票统计:
{chr(10).join(vote_stats)}
━━━━━━━━━━━━━━━━━━━"""
    
    self.result_var.set(display_text)
    
    self._log_industry(
        f"[识别] 📊 投票选举完成 | "
        f"最优:{best_item_name}(ID={best_item_id}) | "
        f"原始结果:{results}"
    )
