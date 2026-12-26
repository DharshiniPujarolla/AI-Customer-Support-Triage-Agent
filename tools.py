from google import genai
from google.genai import types


def get_order_status(order_id):

    orders = {
        1024: "Shipped",
        1025: "Delivered",
        1026: "Processing"
    }

    return orders.get(order_id,"Order not found")

def order_eligibility_status(order_id):

    orders = {
        1024: "Shipped",
        1025: "Delivered",
        1026: "Processing"
    }

    status = orders.get(order_id)

    if status is None:
        return "Order not found"

    if status != "Delivered":
        return "Return eligibility cannot be confirmed because the order is not delivered."

    return "Eligible for return, subject to the return policy."

def refund_calculation(amount, deduction=0):

    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        return "INVALID AMOUNT"

    if isinstance(deduction, bool) or not isinstance(deduction, (int, float)):
        return "INVALID DEDUCTION"

    if amount <= 0:
        return "INVALID AMOUNT"

    if deduction < 0:
        return "INVALID DEDUCTION"

    if deduction > amount:
        return "Deduction cannot exceed amount"

    return amount - deduction


get_order_status_declaration = types.FunctionDeclaration(
    name="get_order_status",
    description="Get the status of a customer order",
    parameters={
        "type": "OBJECT",
        "properties": {
            "order_id": {
                "type": "INTEGER"
            }
        },
        "required": ["order_id"]
    }
)

check_return_declaration = types.FunctionDeclaration(
    name="order_eligibility_status",
    description="Check whether a customer order is eligible for return",
    parameters={
        "type": "OBJECT",
        "properties": {
            "order_id": {
                "type": "INTEGER"
            }
        },
        "required": ["order_id"]
    }
)

refund_declaration = types.FunctionDeclaration(
    name="refund_calculation",
    description="Calculate the refund after applying a deduction",
    parameters={
        "type": "OBJECT",
        "properties": {
            "amount": {"type": "NUMBER"},
            "deduction": {"type": "NUMBER"}
        },
        "required": ["amount", "deduction"]
    }
)

customer_support_tools = types.Tool(
    function_declarations=[
        get_order_status_declaration,
        check_return_declaration,
        refund_declaration
    ]
)
