import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Twist


class WarehouseController(Node):

    def __init__(self):

        # Create ROS 2 node
        super().__init__('warehouse_controller')

        # ====================================================
        # PUBLISHERS
        # ====================================================

        # Robot 1 velocity publisher
        self.robot1_cmd_pub = self.create_publisher(
            Twist,
            '/robot1/cmd_vel',
            10
        )

        # Robot 2 velocity publisher
        self.robot2_cmd_pub = self.create_publisher(
            Twist,
            '/robot2/cmd_vel',
            10
        )

        # Robot 3 velocity publisher
        self.robot3_cmd_pub = self.create_publisher(
            Twist,
            '/robot3/cmd_vel',
            10
        )

        # ====================================================
        # TIMER
        # ====================================================

        # Run controller at 20 Hz
        self.timer_period = 0.05

        self.timer = self.create_timer(
            self.timer_period,
            self.control_loop
        )

        self.get_logger().info(
            'Warehouse controller started.'
        )

    # ========================================================
    # CONTROL LOOP
    # ========================================================

    def control_loop(self):

        # For this first ROS test, all robots are stopped.
        #
        # Later this is where our formation + goal controller
        # will calculate v and omega.

        robot1_cmd = Twist()
        robot2_cmd = Twist()
        robot3_cmd = Twist()

        # Robot 1
        robot1_cmd.linear.x = 0.0
        robot1_cmd.angular.z = 0.0

        # Robot 2
        robot2_cmd.linear.x = 0.0
        robot2_cmd.angular.z = 0.0

        # Robot 3
        robot3_cmd.linear.x = 0.0
        robot3_cmd.angular.z = 0.0

        # Publish commands
        self.robot1_cmd_pub.publish(robot1_cmd)
        self.robot2_cmd_pub.publish(robot2_cmd)
        self.robot3_cmd_pub.publish(robot3_cmd)


def main(args=None):

    rclpy.init(args=args)

    node = WarehouseController()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:

        node.destroy_node()

        rclpy.shutdown()


if __name__ == '__main__':
    main()