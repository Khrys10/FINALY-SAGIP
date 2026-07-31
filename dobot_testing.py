from serial.tools import list_ports

from pydobot import Dobot
import time

port = list_ports.comports()[0].device
device = Dobot(port=port)

device.move_to(250, 0, 50, 0, wait=False)
device.move_to(250, 50, 50, 0, mode='jump', jump=30, wait=True)  # we wait until this movement is done before continuing

device.suck(enable=True)
time.sleep(5)
device.suck(enable=False)

device.close()