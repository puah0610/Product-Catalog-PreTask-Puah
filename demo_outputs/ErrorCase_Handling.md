# Error Case: Unknown Product ID

The user asks directly for details for `P-9999`, which is not a catalog item.
The agent declines to invent details and asks the user to search by product
type, SKU, or description instead.

This shows a graceful response to an unknown ID. In this transcript the agent
does not call the details tool; it handles the request at the conversation
level by asking for a catalog search.
