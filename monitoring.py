
def log_event(event):
    with open("logs/monitor.log","a") as f:
        f.write(event + "\n")
