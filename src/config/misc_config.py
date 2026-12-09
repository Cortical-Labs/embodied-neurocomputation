from cl.app.model import ChannelList
from pydantic import BaseModel

class ActionChannelMap(BaseModel):
    """ Configuration for mapping actions to channels. """
    name: str
    """ Name of this action. """
    channels: ChannelList
    """ Channels associated with this action. """
